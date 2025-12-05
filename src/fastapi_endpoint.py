from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

app = FastAPI(title="Smart Retail Forecasting API",
              description="API for sales forecasting using trained ML models.",
              version="1.0.0")

templates = Jinja2Templates(directory="frontend")


@app.get("/")
async def read_root():
    """Health check endpoint."""
    return {"status": "API is running successfully"}


# class Smart_Retail_App(FastAPI):
    
#     store_id: int
#     product_id: int
#     date: str
    

# @app.get("/predict")
# async def get_prediction_page(request: Smart_Retail_App):
#     """Render the prediction page."""
#     return templates.TemplateResponse("predict.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
async def submit_prediction(request: Request,
                            store_id: int = Form(...),
                            product_id: int = Form(...),
                            date: str = Form(...)):
    """Handle form submit, call model and render results.
    Replace the dummy prediction with real model inference as needed.
    """

    predicted_sales = round((store_id * 0.1 + product_id * 0.05), 2)

    context = {
        "request": request,
        "store_id": store_id,
        "product_id": product_id,
        "date": date,
        "prediction": predicted_sales
    }
    return templates.TemplateResponse("predict.html", context)