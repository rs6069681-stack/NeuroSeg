# U-Net weights

Put the trained `model.pth` here (this folder), so the path is `NeuroSeg/models/model.pth`.
`unet_lgg.pth` also works, or set the environment variable `NEUROSEG_UNET_MODEL` to another path.

Expected model: `segmentation_models_pytorch.Unet("resnet34", in_channels=3, classes=1)`, saved with
`torch.save(model.state_dict(), "model.pth")`. Install the packages with `pip install -r requirements-ai.txt`.

The file is about 100 MB and is not committed to git (see `.gitignore`).
Without it, NeuroSeg still runs; only the "AI (U-Net)" option shows a message instead of a result.
