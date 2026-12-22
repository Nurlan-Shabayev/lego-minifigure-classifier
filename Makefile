.PHONY: install data train evaluate export web app test lint synthetic docker

install:
	pip install -e ".[app,export,dev]"

data:
	python -m minifig.data --metadata-url $(URL) --images-zip $(ZIP)

train:
	python -m minifig.train --arch resnet18 --mode probe --epochs 6
	python -m minifig.train --arch resnet18 --mode finetune
	python -m minifig.train --arch convnext_tiny --mode finetune --batch-size 16

evaluate:
	python -m minifig.evaluate

export:
	python -m minifig.export

web:
	cd web && python -m http.server 8000

app:
	python app/app.py

synthetic:
	python -m minifig.synthetic && python -m minifig.data

test:
	pytest -q

lint:
	ruff check .

docker:
	docker build -t minifig-app .
	docker run --rm -p 7860:7860 minifig-app
