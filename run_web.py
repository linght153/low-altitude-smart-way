"""启动 Web 服务。

运行后访问 http://localhost:8000
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 50)
    print("  低空智途 — Web 服务启动中...")
    print("  访问: http://localhost:8000")
    print("=" * 50)
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
