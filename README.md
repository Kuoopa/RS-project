# Mirror-Base Docker Pack

Use this when Docker Desktop cannot reach Docker Hub token endpoint (auth.docker.io).  
It pulls the base image from a **mirror domain** (DaoCloud/163/USTC/Tencent).

## Try in order
Edit `Dockerfile` line 5 (BASE_IMAGE) to one of:
```
docker.m.daocloud.io/pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
hub-mirror.c.163.com/pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
mirror.ccs.tencentyun.com/pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
docker.mirrors.ustc.edu.cn/pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
```
Build after each change until it works.

## Build
```bash
docker compose build
# or:
# docker build -t jiugge-rs:env-mirror .
```

## Run
```bash
docker compose up
```
(or use docker run manually as in the stable README)

## If still failing
- Configure Docker Desktop → Settings → Docker Engine:
```
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://hub-mirror.c.163.com",
    "https://mirror.ccs.tencentyun.com",
    "https://docker.mirrors.ustc.edu.cn"
  ],
  "features": { "buildkit": true }
}
```
Apply & Restart, then build again.

## Offline fallback
Ask a colleague to run:
```
docker pull pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
docker save pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime -o base_pytorch_2.3.1_cu121.tar
```
Copy the tar to your machine and import:
```
docker load -i base_pytorch_2.3.1_cu121.tar
```
Then your Dockerfile can stay as:
```
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
```
and it will use the local cache.
