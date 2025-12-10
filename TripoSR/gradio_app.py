import os
import tempfile
import argparse
import numpy as np
import gradio as gr
import torch
import rembg
from PIL import Image
from functools import partial
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation

device = "cuda:0" if torch.cuda.is_available() else "cpu"


model = TSR.from_pretrained(
    "stabilityai/TripoSR",
    config_name="config.yaml",
    weight_name="model.ckpt",
)
model.renderer.set_chunk_size(8192)  
model.to(device)


rembg_session = rembg.new_session()


UPLOAD_DIR = "uploads/"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def check_input_image(input_image):
    if input_image is None:
        raise gr.Error("No image captured!")


def save_captured_image(image):
    file_path = os.path.join(UPLOAD_DIR, "captured_image.png")
    image.save(file_path)
    return file_path


def preprocess(input_image, do_remove_background, foreground_ratio):
    def fill_background(image):
        image = np.array(image).astype(np.float32) / 255.0
        image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
        image = Image.fromarray((image * 255.0).astype(np.uint8))
        return image

    if do_remove_background:
        image = input_image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        image = input_image
        if image.mode == "RGBA":
            image = fill_background(image)

    return image


def generate(image, mc_resolution, formats=["obj", "glb"]):
    scene_codes = model(image, device=device)
    mesh = model.extract_mesh(scene_codes, True, resolution=mc_resolution)[0]
    mesh = to_gradio_3d_orientation(mesh)
    rv = []
    for format in formats:
        mesh_path = tempfile.NamedTemporaryFile(suffix=f".{format}", delete=False)
        mesh.export(mesh_path.name)
        rv.append(mesh_path.name)
    return rv


with gr.Blocks(title="Real-Time Camera Capture & 3D Processing") as interface:
    gr.Markdown("""
    # Real-Time Camera Capture & 3D Model Generation  
    **Capture an image using your camera, process it, and generate a 3D model dynamically.**  
    """)

    with gr.Row(variant="panel"):
        with gr.Column():
            input_image = gr.Image(label="Capture Image", image_mode="RGBA", sources=["upload", "webcam"], type="pil")
            processed_image = gr.Image(label="Processed Image", interactive=False)

            do_remove_background = gr.Checkbox(label="Remove Background", value=True)
            foreground_ratio = gr.Slider(label="Foreground Ratio", minimum=0.5, maximum=1.0, value=0.85, step=0.05)
            mc_resolution = gr.Slider(label="Marching Cubes Resolution", minimum=32, maximum=320, value=256, step=32)

            submit = gr.Button("Process & Generate 3D Model", variant="primary")

        with gr.Column():
            with gr.Tab("OBJ"):
                output_model_obj = gr.Model3D(label="Output Model (OBJ Format)", interactive=False)
            with gr.Tab("GLB"):
                output_model_glb = gr.Model3D(label="Output Model (GLB Format)", interactive=False)


    submit.click(fn=check_input_image, inputs=[input_image]).success(
        fn=save_captured_image, inputs=[input_image], outputs=[]
    ).success(
        fn=preprocess, inputs=[input_image, do_remove_background, foreground_ratio], outputs=[processed_image]
    ).success(
        fn=generate, inputs=[processed_image, mc_resolution], outputs=[output_model_obj, output_model_glb]
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860, help='Port to run the server')
    parser.add_argument("--listen", action='store_true', help="Allow external access")
    parser.add_argument("--share", action='store_true', help="Enable public Gradio link")
    args = parser.parse_args()

    interface.launch(
        share=args.share,
        server_name="0.0.0.0" if args.listen else None,
        server_port=args.port
    )
