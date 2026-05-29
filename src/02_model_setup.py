"""
02_model_setup.py
─────────────────
Qwen2.5-7B-Instruct modelini RTX 3060 Ti üzerinde
4-bit NF4 quantization ile yükler ve test eder.

Çalıştırma:
    python src/02_model_setup.py
"""

import sys
import gc
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    logger,
    MODEL_ID,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    DO_SAMPLE,
    print_device_info,
    clean_translation_output,
)


def get_bnb_config() -> BitsAndBytesConfig:
    """4-bit NF4 quantization yapılandırması (RTX 3060 Ti 8GB için optimal)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          # Normal Float 4 – kalite için en iyi
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,      # Double quantization → daha az VRAM
    )


def load_model_and_tokenizer(model_id: str = MODEL_ID):
    """
    Qwen2.5-7B-Instruct modelini yükle.

    Returns:
        tuple: (model, tokenizer)
    """
    logger.info(f"Model yükleniyor: {model_id}")
    logger.info("4-bit NF4 quantization kullanılıyor (RTX 3060 Ti 8GB için)")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        padding_side="left",
    )

    bnb_config = get_bnb_config()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="cuda",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model.eval()  # Inference modu

    # VRAM kullanımını raporla
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        logger.info(f"VRAM kullanımı → Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB")

    logger.info("[OK] Model başarıyla yüklendi!")
    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    do_sample: bool = DO_SAMPLE,
) -> str:
    """
    Modelden metin üret.

    Args:
        model: Yüklü Qwen modeli
        tokenizer: Qwen tokenizer
        prompt: Giriş prompt metni
        max_new_tokens: Maksimum yeni token sayısı
        temperature: Sampling sıcaklığı
        do_sample: Sampling kullanılsın mı?

    Returns:
        str: Üretilen metin (sadece yeni tokenlar)
    """
    # Chat template formatında mesaj oluştur
    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional translator specializing in English to Turkish translation. "
                "Provide accurate, natural, and fluent translations. "
                "Output only the translation without explanations or commentary."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    # Qwen chat template uygula
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.05,
        )

    # Sadece yeni tokenları decode et (input kısmını atla)
    new_tokens = outputs[0][input_len:]
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return generated.strip()


def test_model(model, tokenizer) -> None:
    """Modeli basit bir çeviri örneği ile test et."""
    print("\n" + "=" * 60)
    print("🧪 MODEL TEST")
    print("=" * 60)

    test_sentences = [
        "The weather is very nice today.",
        "Artificial intelligence is transforming the world.",
        "I would like to order a coffee, please.",
    ]

    for sent in test_sentences:
        prompt = f"Translate the following English sentence to Turkish:\n\n{sent}"
        result = generate_text(model, tokenizer, prompt)
        print(f"\n  EN: {sent}")
        print(f"  TR: {result}")

    print("\n" + "=" * 60)


def main():
    print("\n" + "=" * 60)
    print("  PART 2 – Model Kurulumu")
    print("=" * 60)

    # Donanım bilgisi
    print_device_info()

    if not torch.cuda.is_available():
        logger.error("[ERROR] CUDA bulunamadı! GPU sürücülerini kontrol edin.")
        sys.exit(1)

    # Model yükle
    model, tokenizer = load_model_and_tokenizer()

    # Test et
    test_model(model, tokenizer)

    # Belleği temizle (diğer scriptlerin çalışması için)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("Model belleği temizlendi.")

    print("\n[OK] Model kurulumu başarılı!")
    print(f"  Kullanılan model: {MODEL_ID}")
    print("  Quantization: 4-bit NF4 (double quant)")
    print("  Device: CUDA (RTX 3060 Ti)")


if __name__ == "__main__":
    main()
