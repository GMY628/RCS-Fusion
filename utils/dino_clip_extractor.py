from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from transformers import AutoImageProcessor, Dinov2WithRegistersModel
from transformers import CLIPImageProcessor, CLIPVisionModel


DINO_MODEL = "facebook/dinov2-with-registers-base"
CLIP_MODEL = "openai/clip-vit-base-patch16"


def extract_relation_features(a, b, fused=None, *, device, dino_model, clip_model):
    """Return DINO 4/8 and CLIP 6 maps for each supplied image batch."""
    dino = extractDinoShallowFeatures(
        a, b, fused, dinoModelName=dino_model, device=device, layers=(4, 8)
    )
    clip = extractClipShallowFeatures(
        a, b, fused, clipModelName=clip_model, device=device, layers=(6,), track_fusion_grad=True
    )
    return {
        key: (dino["layer4"][key], dino["layer8"][key], clip["layer6"][key])
        for key in dino["layer4"]
    }


def extractDinoShallowFeatures(
    imageA: torch.Tensor,
    imageB: torch.Tensor,
    fusionImage: torch.Tensor | None = None,
    dinoModelName: str = DINO_MODEL,
    device: str = "cuda",
    useAmp: bool = True,
    inputSize: int = 224,
    *,
    layers: tuple[int, ...] = (1, 4, 6, 8),
):
    if imageA.dim() == 3:
        imageA = imageA.unsqueeze(0)
    if imageB.dim() == 3:
        imageB = imageB.unsqueeze(0)

    targetDevice = torch.device(device if ("cuda" not in device or torch.cuda.is_available()) else "cpu")

    imageA = imageA.to(targetDevice, non_blocking=True).float()
    imageB = imageB.to(targetDevice, non_blocking=True).float()

    needBuildTeacher = (
        (not hasattr(extractDinoShallowFeatures, "_dinoModel"))
        or (not hasattr(extractDinoShallowFeatures, "_teacherDevice"))
        or (not hasattr(extractDinoShallowFeatures, "_dinoModelName"))
        or (not hasattr(extractDinoShallowFeatures, "_inputSize"))
        or (extractDinoShallowFeatures._teacherDevice != str(targetDevice))
        or (extractDinoShallowFeatures._dinoModelName != dinoModelName)
        or (extractDinoShallowFeatures._inputSize != inputSize)
    )

    if needBuildTeacher:
        dinoProcessor = AutoImageProcessor.from_pretrained(dinoModelName)
        dinoModel = Dinov2WithRegistersModel.from_pretrained(dinoModelName).to(targetDevice)
        dinoModel.eval()
        dinoModel.requires_grad_(False)

        dinoImageMean = getattr(dinoProcessor, "image_mean", [0.485, 0.456, 0.406])
        dinoImageStd = getattr(dinoProcessor, "image_std", [0.229, 0.224, 0.225])

        extractDinoShallowFeatures._dinoModel = dinoModel
        extractDinoShallowFeatures._teacherDevice = str(targetDevice)
        extractDinoShallowFeatures._dinoModelName = dinoModelName
        extractDinoShallowFeatures._inputSize = inputSize
        extractDinoShallowFeatures._patchSize = dinoModel.config.patch_size
        extractDinoShallowFeatures._numRegisters = getattr(dinoModel.config, "num_register_tokens", 4)
        extractDinoShallowFeatures._hiddenSize = dinoModel.config.hidden_size
        extractDinoShallowFeatures._dinoMean = torch.tensor(
            dinoImageMean, dtype=torch.float32, device=targetDevice
        ).view(1, 3, 1, 1)
        extractDinoShallowFeatures._dinoStd = torch.tensor(
            dinoImageStd, dtype=torch.float32, device=targetDevice
        ).view(1, 3, 1, 1)

    dinoModel = extractDinoShallowFeatures._dinoModel
    patchSize = extractDinoShallowFeatures._patchSize
    numRegisters = extractDinoShallowFeatures._numRegisters
    hiddenSize = extractDinoShallowFeatures._hiddenSize
    dinoMean = extractDinoShallowFeatures._dinoMean
    dinoStd = extractDinoShallowFeatures._dinoStd

    def prepareImage(image: torch.Tensor):
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        if image.max() > 1.5:
            image = image / 255.0
        image = image.clamp(0.0, 1.0)
        if image.shape[-2:] != (inputSize, inputSize):
            image = F.interpolate(
                image,
                size=(inputSize, inputSize),
                mode="bilinear",
                align_corners=False,
            )
        return (image - dinoMean) / dinoStd

    def tokensToFeatureMap(hiddenState: torch.Tensor, h: int, w: int):
        gridH = h // patchSize
        gridW = w // patchSize
        tokenStart = 1 + numRegisters
        feat = hiddenState[:, tokenStart:, :].transpose(1, 2).reshape(-1, hiddenSize, gridH, gridW)
        return F.normalize(feat, dim=1).contiguous()

    pixelValuesA = prepareImage(imageA)
    pixelValuesB = prepareImage(imageB)

    pixelValuesAB = torch.cat([pixelValuesA, pixelValuesB], dim=0)
    batchA = pixelValuesA.shape[0]

    useCudaAmp = bool(useAmp and targetDevice.type == "cuda")

    with torch.no_grad():
        with autocast(enabled=useCudaAmp):
            dinoOutAB = dinoModel(
                pixel_values=pixelValuesAB,
                output_hidden_states=True,
            )

    hAB, wAB = pixelValuesAB.shape[-2:]
    features = {}
    for layer in layers:
        featAB = F.normalize(tokensToFeatureMap(dinoOutAB.hidden_states[layer], hAB, wAB), dim=1)
        features[f"layer{layer}"] = {"A": featAB[:batchA], "B": featAB[batchA:]}

    if fusionImage is not None:
        if fusionImage.dim() == 3:
            fusionImage = fusionImage.unsqueeze(0)
        pixelValuesF = prepareImage(fusionImage.to(targetDevice, non_blocking=True).float())
        with autocast(enabled=useCudaAmp):
            dinoOutF = dinoModel(pixel_values=pixelValuesF, output_hidden_states=True)
        hF, wF = pixelValuesF.shape[-2:]
        for layer in layers:
            featF = tokensToFeatureMap(dinoOutF.hidden_states[layer], hF, wF)
            features[f"layer{layer}"]["F"] = F.normalize(featF, dim=1)

    return features


def extractClipShallowFeatures(
    imageA: torch.Tensor,
    imageB: torch.Tensor,
    fusionImage: torch.Tensor | None = None,
    clipModelName: str = CLIP_MODEL,
    device: str = "cuda",
    useAmp: bool = True,
    inputSize: int = 224,
    *,
    layers: tuple[int, ...] = (1, 4, 6, 8),
    track_fusion_grad: bool = False,
):
    if imageA.dim() == 3:
        imageA = imageA.unsqueeze(0)
    if imageB.dim() == 3:
        imageB = imageB.unsqueeze(0)

    targetDevice = torch.device(device if ("cuda" not in device or torch.cuda.is_available()) else "cpu")

    imageA = imageA.to(targetDevice, non_blocking=True).float()
    imageB = imageB.to(targetDevice, non_blocking=True).float()

    needBuildTeacher = (
        (not hasattr(extractClipShallowFeatures, "_clipModel"))
        or (not hasattr(extractClipShallowFeatures, "_teacherDevice"))
        or (not hasattr(extractClipShallowFeatures, "_clipModelName"))
        or (not hasattr(extractClipShallowFeatures, "_inputSize"))
        or (extractClipShallowFeatures._teacherDevice != str(targetDevice))
        or (extractClipShallowFeatures._clipModelName != clipModelName)
        or (extractClipShallowFeatures._inputSize != inputSize)
    )

    if needBuildTeacher:
        clipProcessor = CLIPImageProcessor.from_pretrained(clipModelName)
        if clipModelName == CLIP_MODEL:
            clipModel = CLIPVisionModel.from_pretrained(clipModelName, use_safetensors=False)
        else:
            clipModel = CLIPVisionModel.from_pretrained(clipModelName)
        clipModel.to(targetDevice)
        clipModel.eval()
        clipModel.requires_grad_(False)

        clipImageMean = clipProcessor.image_mean
        clipImageStd = clipProcessor.image_std

        extractClipShallowFeatures._clipModel = clipModel
        extractClipShallowFeatures._teacherDevice = str(targetDevice)
        extractClipShallowFeatures._clipModelName = clipModelName
        extractClipShallowFeatures._inputSize = inputSize
        extractClipShallowFeatures._patchSize = clipModel.config.patch_size
        extractClipShallowFeatures._hiddenSize = clipModel.config.hidden_size
        extractClipShallowFeatures._clipMean = torch.tensor(
            clipImageMean, dtype=torch.float32, device=targetDevice
        ).view(1, 3, 1, 1)
        extractClipShallowFeatures._clipStd = torch.tensor(
            clipImageStd, dtype=torch.float32, device=targetDevice
        ).view(1, 3, 1, 1)

    clipModel = extractClipShallowFeatures._clipModel
    patchSize = extractClipShallowFeatures._patchSize
    hiddenSize = extractClipShallowFeatures._hiddenSize
    clipMean = extractClipShallowFeatures._clipMean
    clipStd = extractClipShallowFeatures._clipStd

    def prepareImage(image: torch.Tensor):
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        if image.max() > 1.5:
            image = image / 255.0
        image = image.clamp(0.0, 1.0)
        if image.shape[-2:] != (inputSize, inputSize):
            image = F.interpolate(
                image,
                size=(inputSize, inputSize),
                mode="bilinear",
                align_corners=False,
            )
        return (image - clipMean) / clipStd

    def tokensToFeatureMap(hiddenState: torch.Tensor, h: int, w: int):
        gridH = h // patchSize
        gridW = w // patchSize
        tokenStart = 1
        feat = hiddenState[:, tokenStart:, :].transpose(1, 2).reshape(-1, hiddenSize, gridH, gridW)
        return F.normalize(feat, dim=1).contiguous()

    pixelValuesA = prepareImage(imageA)
    pixelValuesB = prepareImage(imageB)

    pixelValuesAB = torch.cat([pixelValuesA, pixelValuesB], dim=0)
    batchA = pixelValuesA.shape[0]

    useCudaAmp = bool(useAmp and targetDevice.type == "cuda")

    with torch.no_grad():
        with autocast(enabled=useCudaAmp):
            clipOutAB = clipModel(
                pixel_values=pixelValuesAB,
                output_hidden_states=True,
            )

    hAB, wAB = pixelValuesAB.shape[-2:]
    features = {}
    for layer in layers:
        featAB = F.normalize(tokensToFeatureMap(clipOutAB.hidden_states[layer], hAB, wAB), dim=1)
        features[f"layer{layer}"] = {"A": featAB[:batchA], "B": featAB[batchA:]}

    if fusionImage is not None:
        if fusionImage.dim() == 3:
            fusionImage = fusionImage.unsqueeze(0)
        pixelValuesF = prepareImage(fusionImage.to(targetDevice, non_blocking=True).float())
        fusion_grad_enabled = track_fusion_grad and torch.is_grad_enabled()
        with torch.set_grad_enabled(fusion_grad_enabled):
            with autocast(enabled=useCudaAmp):
                clipOutF = clipModel(pixel_values=pixelValuesF, output_hidden_states=True)
        hF, wF = pixelValuesF.shape[-2:]
        for layer in layers:
            featF = tokensToFeatureMap(clipOutF.hidden_states[layer], hF, wF)
            features[f"layer{layer}"]["F"] = F.normalize(featF, dim=1)

    return features
