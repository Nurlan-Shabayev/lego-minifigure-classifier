.PHONY: install data train evaluate stats gradcam clip export web deploy deploy-model app test lint synthetic docker all

SEEDS ?= 42 1 2

install:
	pip install -e ".[app,export,dev]"

# URL and ZIP: metadata URL and images zip, for example
# make data URL=https://.../minifigs.json ZIP=data/raw/images.zip
data:
	python -m minifig.data --metadata-url $(URL) --images-zip $(ZIP) --other-class

train:
	python -m minifig.train --arch resnet18 --mode probe --epochs 6
	python -m minifig.train --arch resnet18 --mode finetune
	for s in $(SEEDS); do python -m minifig.train --arch convnext_tiny --mode finetune --batch-size 16 --seed $$s; done

evaluate:
	python -m minifig.evaluate

stats:
	python -m minifig.stats

gradcam:
	python -m minifig.gradcam

clip:
	pip install -e ".[clip]"
	python -m minifig.clip_baseline

export:
	python -m minifig.export

all: train evaluate stats gradcam export

web:
	cd web && python -m http.server 8000

deploy:
	python scripts/deploy_space.py

deploy-model:
	python scripts/deploy_space.py --model

app:
	python app/app.py

synthetic:
	python -m minifig.synthetic && python -m minifig.data --other-class --holdout-count 2

test:
	pytest -q

lint:
	ruff check .

docker:
	docker build -t minifig-app .
	docker run --rm -p 7860:7860 minifig-app
