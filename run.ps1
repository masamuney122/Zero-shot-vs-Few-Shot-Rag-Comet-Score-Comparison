# run.ps1 - Windows PowerShell için kolaylık script
# Kullanim: .\run.ps1 [komut]
# Ornekler:
#   .\run.ps1 dataset     -> Dataset hazirla
#   .\run.ps1 index       -> ChromaDB index
#   .\run.ps1 translate   -> Ceviri (tum stratejiler)
#   .\run.ps1 eval        -> Degerlendirme
#   .\run.ps1 all         -> Tam pipeline
#   .\run.ps1 quick       -> Hizli test (10 cumle)
#   .\run.ps1 notebook    -> Jupyter notebook ac

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$cmd = $args[0]

switch ($cmd) {
    "dataset"   { python src/01_dataset_preparation.py }
    "model"     { python src/02_model_setup.py }
    "index"     { python src/03_chromadb_indexing.py }
    "prompts"   { python src/04_prompting_strategies.py }
    "translate" { python src/05_rag_translation.py }
    "eval"      { python src/06_evaluation.py }
    "all"       { python src/run_all.py }
    "quick"     { python src/run_all.py --quick-test }
    "notebook"  { jupyter notebook notebooks/homework2_report.ipynb }
    default {
        Write-Host "Kullanim: .\run.ps1 [komut]"
        Write-Host "Komutlar: dataset, model, index, translate, eval, all, quick, notebook"
    }
}
