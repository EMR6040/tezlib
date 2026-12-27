# tezlib (v2): tez pilotu kod paketi

## Kurulum (her yeni zip sürümünde bir kez)
1. `tezlib.zip` dosyasını Drive'daki `tez_pilot` klasörüne yükleyin (eskisinin üzerine yazın).
2. Colab'de (CPU çalışma zamanı yeterli):

```python
from google.colab import drive
drive.mount("/content/drive")
!cd /content/drive/MyDrive/tez_pilot && rm -rf code && mkdir code && unzip -q tezlib.zip -d code
!cd /content/drive/MyDrive/tez_pilot/code && python -m tezlib.selftest
!cd /content/drive/MyDrive/tez_pilot/code && python -c "from tezlib.version import code_hash; print(code_hash())"
```
Beklenen: `TÜM KONTROLLER GEÇTİ` ve kod özeti `df299b872926cb9c` (prereg.json'daki ile aynı).

## Her oturumun başında (L4 GPU)
```python
import sys
sys.path.insert(0, "/content/drive/MyDrive/tez_pilot/code")
from tezlib.llm import LLM
from tezlib import prompts, data, pipeline, analysis, confirmatory
llm = LLM.load()
P = prompts.get_prompts("v4b")
dev = data.load_dev()
```

## Bağlamsız baseline (dev, 30 çağrı)
```python
from tezlib.metrics import match
cb = pipeline.run_closed_book("dev", dev, llm)
print("bağlamsız doğru:", sum(match(r["answer"], r["gold"]) for r in cb), "/", len(cb))
```

## Test koşusu (YALNIZCA ön kayıt Drive'a yüklendikten ve gözden geçirildikten sonra)
```python
block1, block2 = data.test_blocks(data.load_test())
out1 = pipeline.run_set("test_block1", block1, llm, P)   # bir kez
confirmatory.report(out1, "blok 1 (birincil)")
```
Blok 2 (tekrar) aynı şekilde `test_block2` adıyla koşulur. Koşu kesilirse aynı komut kaldığı yerden devam eder.
`test` ile başlayan koşular; `prereg.json` yoksa, kod özeti ön kayıttakinden farklıysa ya da istemler dondurulandan farklıysa başlamaz.
