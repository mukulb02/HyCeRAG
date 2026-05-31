import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.main import chat

app = FastAPI(
    title="HyCeRAG",
    description="Hybrid Cross-Encoder Retrieval-Augmented Generation for Medical QA",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict")
def predict(query: str):
    """GET endpoint — pass query as a URL parameter."""
    try:
        result = chat(query)
        return {
            "response": result["answer"],
            "processing_time": result["processing_time"],
            "metadata": result["metadata"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


@app.post("/predict")
def predict_post(body: QueryRequest):
    """POST endpoint — pass query in the JSON body."""
    try:
        result = chat(body.query)
        return {
            "response": result["answer"],
            "processing_time": result["processing_time"],
            "metadata": result["metadata"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.api:app", host="0.0.0.0", port=port, reload=False)
