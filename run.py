"""Run from the project directory: python run.py"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("docsearch.api:app_factory", factory=True, host="127.0.0.1", port=8000)
