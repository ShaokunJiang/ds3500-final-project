from fastapi import FastAPI

from src.customer_stats import router as stats_router

app = FastAPI(title="Ad Recommender API")

app.include_router(stats_router)