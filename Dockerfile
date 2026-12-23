# Test image only, never the live one: the hand finder's old setup (/opt/hoi-old) beside the new one (/opt/hoi), to run the same
# pictures through both on one card.
FROM ghcr.io/25tyler/gpu-worker-base:boot-787-1221 AS old
FROM ghcr.io/25tyler/gpu-worker-base:5f7d9125d78a9d1527fd515767cddd47fecb2837
COPY --from=old /root/.local/share/uv/python /root/.local/share/uv/python
COPY --from=old /opt/hoi /opt/hoi-old
RUN cd /tmp && for d in hoi-old hoi; do PYTHONPATH=/opt/$d/HOI-DETR /opt/$d/bin/python -c "import torch, mmcv, mmcv.ops, mmdet; print(torch.__version__, mmcv.__file__, mmdet.__file__)" || exit 1; done && \
    /opt/hoi-old/bin/python -c "import torch; assert torch.__version__.startswith('2.0.1')" && \
    /opt/hoi/bin/python -c "import torch; assert torch.__version__.startswith('2.14.1')"
