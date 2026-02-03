#!/usr/bin/env python3
"""
Converted from `notebook/demo_single_object.ipynb` to a runnable script.

Usage:
    python demo_single.py

It expects to be placed at the repository root and will use the `notebook` package
for model utilities (the original notebook imports `inference` from the notebook
directory). Paths are set so outputs are written to the same locations as the
notebook (under `notebook/gaussians/single`).
"""
import os
import uuid
import argparse
import imageio
import numpy as np

from pathlib import Path

# NOTE: `notebook/` is not necessarily a package. We'll import `inference.py`
# dynamically by inserting `notebook/` into sys.path inside `main()` so the
# script works when executed from the repository root.


def main(tag: str = "hf", seed: int = 42, index: int = 14, interactive: bool = False):
    repo_root = Path(__file__).resolve().parent
    # The notebook used os.getcwd() while running inside the notebook dir. Match
    # that behavior by pointing PATH to the notebook directory inside repo.
    PATH = repo_root / "notebook"

    # Make `notebook/` importable and import the inference helpers from it.
    import sys

    notebook_path = str(PATH)
    if notebook_path not in sys.path:
        sys.path.insert(0, notebook_path)

    # Now import the helper functions from notebook/inference.py (same names as
    # the original notebook). Importing here avoids requiring `notebook` to be a
    # proper package with __init__.py.
    from inference_latent import (
        Inference,
        ready_gaussian_for_video_rendering,
        render_video,
        load_image,
        load_single_mask,
        display_image,
        make_scene,
        interactive_visualizer,
    )

    # checkpoint config path (matches original notebook logic)
    config_path = (repo_root / "checkpoints" / tag / "pipeline_latent.yaml").resolve()

    print(f"Using config: {config_path}")
    print("Initializing Inference (this may take a while)...")
    inference = Inference(str(config_path), compile=False)

    # Input image (same example used in the notebook)
    IMAGE_PATH = PATH / "images" / "self" / "image.png"
    IMAGE_NAME = os.path.basename(os.path.dirname(str(IMAGE_PATH)))

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    print(f"Loading image: {IMAGE_PATH}")
    image = load_image(str(IMAGE_PATH))
    print(f"Loading mask index={index} from folder: {IMAGE_PATH.parent}")
    mask = load_single_mask(str(IMAGE_PATH.parent), index=index)
    # Notebook displayed this in the cell output; here we call it so any
    # side-effects (saving/preview) happen. It may be no-op outside notebook.
    display_image(image, masks=[mask])
    import time
    # run model
    print("Running inference...")
    # for i in range(3):
    #     print(f"  Warmup step {i+1}/3...")
    #     _ = inference(image, mask, seed=seed)
    # for i in range(5):
    #     print(f"  Timed step {i+1}/5...")
    #     start_time = time.time()
    #     _ = inference(image, mask, seed=seed)
    #     end_time = time.time()
    #     print(f"    Inference time: {end_time - start_time:.2f}s")
    # calculate average time
    total_time = 0.0
    image = np.repeat(image[np.newaxis, ...], 4, axis=0)
    mask = np.repeat(mask[np.newaxis, ...], 4, axis=0)
    for i in range(10):
        start_time = time.time()
        _ = inference(image, mask, seed=seed)
        end_time = time.time()
        total_time += end_time - start_time
    avg_time = total_time / 10
    print(f"Average inference time over 10 runs: {avg_time:.2f}s")
    return
    # output = inference(image, mask, seed=seed)

    # ensure output dirs exist
    out_ply_dir = PATH / "gaussians" / "single"
    out_ply_dir.mkdir(parents=True, exist_ok=True)

    # export gaussian splat (as point cloud)
    out_ply = out_ply_dir / f"{IMAGE_NAME}.ply"
    print(f"Saving PLY to {out_ply}")
    output["gs"].save_ply(str(out_ply))

    # render gaussian splat -> gif (same parameters as notebook)
    print("Rendering video frames (this may take time)...")
    scene_gs = make_scene(output)
    scene_gs = ready_gaussian_for_video_rendering(scene_gs)

    video = render_video(
        scene_gs,
        r=1,
        fov=60,
        pitch_deg=15,
        yaw_start_deg=-45,
        resolution=512,
    )["color"]

    out_gif = out_ply_dir / f"{IMAGE_NAME}.gif"
    print(f"Saving GIF to {out_gif}")
    imageio.mimsave(
        str(out_gif),
        video,
        format="GIF",
        duration=1000 / 30,  # notebook default assumed 30fps
        loop=0,
    )

    print(f"Saved gif -> {out_gif}")

    if interactive:
        # interactive visualizer may open a separate window
        print("Launching interactive visualizer (may take time)...")
        interactive_visualizer(str(out_ply))
    else:
        # Provide the user the path to the results
        print("Finished. Outputs:")
        print(f"  PLY: {out_ply}")
        print(f"  GIF: {out_gif}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-object demo from notebook as script")
    parser.add_argument("--tag", type=str, default="hf", help="checkpoint tag folder under checkpoints/")
    parser.add_argument("--seed", type=int, default=42, help="random seed passed to inference")
    parser.add_argument("--index", type=int, default=0, help="mask index to load in notebook dataset folder")
    parser.add_argument("--interactive", action="store_true", help="launch interactive_visualizer at end")
    args = parser.parse_args()

    main(tag=args.tag, seed=args.seed, index=args.index, interactive=args.interactive)
