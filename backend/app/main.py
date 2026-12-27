import logging, os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()
from app.api.routes import router

logging.basicConfig(level=os.getenv("LOG_LEVEL","INFO"))
app=FastAPI(title="AI Dataset Negotiator",version="1.0.0",description="Dataset discovery across Hugging Face, OpenML and UCI.")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_credentials=True,allow_methods=["*"],allow_headers=["*"])
app.include_router(router)
@app.get("/")
async def root(): return {"name":"AI Dataset Negotiator","docs":"/docs","health":"/api/health"}
