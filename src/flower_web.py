from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from omegaconf import OmegaConf
from PIL import Image

from src.predict import FlowerClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]


def create_app(classifier=None) -> FastAPI:
    """Created the flower classification web application."""
    cfg = OmegaConf.load(ROOT_DIR / "conf/config.yaml")
    model_dir = ROOT_DIR / cfg.paths.model_dir

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Loaded the classifier when the application starts."""
        app.state.classifier = classifier if classifier is not None else FlowerClassifier(
            model_dir / cfg.paths.model_name,
            model_dir / cfg.paths.labels_name,
            cfg.web.max_image_pixels
        )
        yield

    app = FastAPI(title="Flower Classifier", lifespan=lifespan)

    templates = Jinja2Templates(directory=ROOT_DIR / cfg.web.templates_dir)

    app.mount(
        "/static",
        StaticFiles(directory=ROOT_DIR / cfg.web.static_dir),
        name="static"
    )

    def classify_upload(request: Request, file: UploadFile):
        """Validated and classify an uploaded image."""
        image_bytes = file.file.read(cfg.web.max_upload_bytes + 1)

        if len(image_bytes) > cfg.web.max_upload_bytes:
            raise HTTPException(status_code=413, detail="File is larger than 5 MB.")

        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        try:
            return request.app.state.classifier.predict(image_bytes)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise HTTPException(status_code=400, detail="Invalid or oversized image.") from error

    @app.get("/")
    def home(request: Request):
        """Displayed the image upload page."""
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"result": None, "error": None}
        )

    @app.post("/predict")
    def predict(request: Request, file: Annotated[UploadFile, File()]):
        """Displayed the classification result on the web page."""
        try:
            result = classify_upload(request, file)
        except HTTPException as error:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                context={"result": None, "error": error.detail},
                status_code=error.status_code
            )

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"result": result, "error": None}
        )

    @app.post("/api/predict")
    def predict_api(request: Request, file: Annotated[UploadFile, File()]):
        """Returned classification results as JSON."""
        return classify_upload(request, file)

    @app.get("/health")
    def health():
        """Returned the application health status."""
        return {"status": "ok"}

    return app


app = create_app()