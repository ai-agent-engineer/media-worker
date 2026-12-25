# The machine of every job on the farm (app.py). What the workflows in .github/workflows/ install at each start stands here once: the same ffmpeg (6.1 of
# Ubuntu 24.04), the same packages, the browser of the smoke tests. farm.yml builds it and runs all tests inside.
# From the repository's root: docker build -f farm/Dockerfile .
FROM mcr.microsoft.com/playwright:v1.63.0-noble
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg python3-venv libegl1 libgl1 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/py
ENV PATH=/opt/py/bin:$PATH
WORKDIR /app
RUN npm install --no-audit --no-fund --silent playwright@1.63.0
COPY requirements.txt /tmp/worker.txt
COPY farm/requirements.txt /tmp/farm.txt
RUN pip install -q --no-cache-dir -r /tmp/worker.txt -r /tmp/farm.txt
# every font engine/vidloc.py may draw with, so a job neither waits for Google nor gets a newer cut of a letter
COPY engine/vidloc.py /tmp/
RUN python -c "import sys; sys.path.insert(0, '/tmp'); import vidloc as v; [v.font_file(f, w) for c in v.FONTS.values() for f, ws in c.items() for w in ws]"
# the fonts of engine/film.py: whole files, in the version whose letters are as wide as Creatomate's (Montserrat of 0.4 is wider)
RUN npm install --no-audit --no-fund --silent --prefix /opt/fonts $(printf '@expo-google-fonts/%s@0.2.3 ' montserrat playfair-display plus-jakarta-sans poppins arimo bebas-neue lora tinos inter dancing-script)
COPY engine engine
COPY worker worker
COPY playable playable
