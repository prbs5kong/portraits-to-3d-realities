"""A web page for infer.py: upload a portrait photo, look at the 3D head, download it.

    pip install -r requirements-app.txt
    python app.py             # opens on this computer only
    python app.py --share     # also makes a public link, for Colab
"""
import argparse
import math
import os
import tempfile
import time
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps

from infer import invert, save_views
from wtri.faces import FaceAligner
from wtri.mesh import head_mesh, save_glb, save_ply
from wtri.model import load_model

EXAMPLES = sorted(Path(__file__).resolve().parent.glob('examples/*.jpg'), reverse=True)
TUNE_STEPS, FRAMES = 200, 120
MAX_ANGLE = 40            # degrees to the side, see the README
KEEP = 3600               # seconds until photos and results are deleted

ABOUT = """# From 2D Portraits to 3D Realities
Upload a portrait photo and get a 3D head.
[Project page](https://prbs5kong.github.io/portraits-to-3d-realities) |
[Code](https://github.com/prbs5kong/portraits-to-3d-realities) |
[Paper](https://openaccess.thecvf.com/content/CVPR2024W/3DMV/papers/Oh_From_2D_Portraits_to_3D_Realities_Advancing_GAN_Inversion_for_CVPRW_2024_paper.pdf)"""
NOTES = """Photos are stored only on the computer or Colab session that runs this app, and are deleted after about an hour.

EG3D and the weights are for non-commercial use only."""


def problem(text):
    """A message for the visitor, without a stack trace in the terminal."""
    return gr.Error(text, print_exception=False)


def read_photo(file):
    """Any photo as an RGB array. Transparent parts become white, and very large photos smaller."""
    try:
        image = ImageOps.exif_transpose(Image.open(file))
        image.thumbnail((4096, 4096))
        if image.has_transparency_data:
            image = image.convert('RGBA')
            image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image)
        return np.array(image.convert('RGB'))
    except (OSError, Image.DecompressionBombError):
        raise problem('This file could not be read as a photo. Please use a .jpg, .png or .webp file.')


def make_app(model, align, folder):
    def run(file, closer, progress=gr.Progress()):
        """The files of one visitor are in a folder of their own. Gradio copies them when they are shown, and then the folder is deleted."""
        if file is None:
            raise problem('Please choose a photo first.')
        start, photo = time.time(), read_photo(file)
        progress(0, 'Looking for the face')
        found = align(photo) if min(photo.shape[:2]) >= 32 else None
        if found is None:
            raise problem('No face found. Please use a photo in which one face is large and looks toward the camera.')
        x, z = found[1][3].item(), found[1][11].item()          # position of the camera
        angle = abs(math.degrees(math.atan2(x, z)))
        torch.manual_seed(0)                                    # as in infer.py
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            try:
                progress(.1, 'Fitting the generator to the photo' if closer else 'Finding the codes')
                image, cam, w, generator = invert(model, *found, steps=TUNE_STEPS if closer else 0)
                progress(.4, 'Rendering the video')
                save_views(generator, w, image, cam, path / 'head', FRAMES)
                progress(.9, 'Making the mesh')
                mesh = head_mesh(generator, w)
            except torch.cuda.OutOfMemoryError:
                raise problem('The GPU does not have enough free memory: 6 GB, or 8 GB for the closer version.')
            finally:
                generator = None                                # a tuned generator is only for this photo
                torch.cuda.empty_cache()
            save_ply(mesh, path / 'head.ply')
            save_glb(mesh, path / 'head.glb')
            files = [path / name for name in ('head.mp4', 'head_views.jpg', 'head.glb', 'head.ply')]
            with zipfile.ZipFile(path / 'head.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
                for f in files:
                    archive.write(f, f.name)
            note = f'Finished in {time.time() - start:.0f} seconds.'
            if angle > MAX_ANGLE:
                note += (f' **The head in this photo is turned about {angle:.0f} degrees to the side.** '
                         f'Above {MAX_ANGLE} degrees the result is often poor, so please try a photo that is closer to a front view.')
            video, views, glb, ply = map(str, files)
            yield note, video, glb, views, [str(path / 'head.zip'), video, views, glb, ply]

    # Gradio's 3D viewer stays empty if it starts without a file, so it starts with one white triangle.
    save_glb((np.eye(3, dtype='<f4') / 3, np.full((3, 3), 255), np.array([[0, 1, 2]])), blank := f'{folder}/blank.glb')
    with gr.Blocks(title='From 2D Portraits to 3D Realities', analytics_enabled=False, delete_cache=(KEEP // 6, KEEP)) as app:
        gr.Markdown(ABOUT)
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                photo = gr.Image(label='Photo', type='filepath', sources=['upload', 'clipboard'], height=360)
                photo.preprocess = lambda upload: upload and upload.path      # unopened, so that read_photo can say what is wrong with it
                closer = gr.Checkbox(label='Closer to the photo (slower)', info=f'Also fits the generator to your photo in {TUNE_STEPS} steps.')
                button = gr.Button('Make the 3D head', variant='primary')
                gr.Examples([[str(f)] for f in EXAMPLES], photo, label='Example photos')
            with gr.Column(scale=2):
                note = gr.Markdown('The head in the photo should not be turned more than about 40 degrees to the side.')
                with gr.Row():
                    video = gr.Video(label='Turning head', autoplay=True, loop=True, height=400, interactive=False)
                    model3d = gr.Model3D(blank, label='3D mesh: drag to turn, scroll to zoom', height=400, clear_color=(1, 1, 1, 1), interactive=False)
                views = gr.Image(label='Photo, the same view of the 3D head, and four new views', type='filepath', interactive=False,
                                 buttons=['download', 'fullscreen'])
                files = gr.File(label='Downloads', file_count='multiple', interactive=False)
        gr.Markdown(NOTES)
        button.click(run, [photo, closer], [note, video, model3d, views, files], api_name='run', concurrency_limit=1, show_progress_on=video)
    return app.queue(max_size=20)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--share', action='store_true', help='make a public link. Everyone who has the link can use the app')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('This app needs an NVIDIA GPU, and PyTorch does not see one. '
                         'On Colab, choose Runtime > Change runtime type > T4 GPU and start again.')
    model, align = load_model(), FaceAligner()
    with tempfile.TemporaryDirectory() as folder:               # everything Gradio stores, deleted when the app stops
        os.environ['GRADIO_TEMP_DIR'] = folder
        make_app(model, align, folder).launch(server_name='127.0.0.1', share=args.share, run_history=False, footer_links=['gradio'],
                                      theme=gr.themes.Default(primary_hue='neutral'))
