# Image of the code_interpreter sandbox pods (llmate.code-interpreter.kubernetes.image).
# Pin the published image by digest in the config. The pods run it under gVisor, non-root, with a read-only root fs
# and no network: packages are baked in here, nothing is installed at run time.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
        numpy==2.2.* pandas==2.2.* scipy==1.15.* matplotlib==3.10.* sympy==1.13.* \
        openpyxl==3.1.* pillow==11.* tabulate==0.9.* \
    && useradd --uid 10001 --create-home --home-dir /home/sandbox sandbox \
    && mkdir -p /mnt/data && chown 10001:10001 /mnt/data

COPY executor.py /opt/llmate/executor.py

USER 10001
WORKDIR /mnt/data
ENV MPLCONFIGDIR=/tmp HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["python", "/opt/llmate/executor.py"]
