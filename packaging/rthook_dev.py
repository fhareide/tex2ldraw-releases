# Runtime hook of a local build made with TEX2LDRAW_WITH_SETS=1 (packaging/tex2ldraw.spec): turns on
# the developer features (whole sets as LDraw models) that build carries; TEX2LDRAW_DEV=0 still wins.
import os

os.environ.setdefault("TEX2LDRAW_DEV", "1")
