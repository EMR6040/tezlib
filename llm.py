"""Qwen yükleme ve tek çağrılık sohbet arayüzü. torch/transformers yalnızca burada içe aktarılır."""
import time

from .config import MODEL_NAME


class LLM:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok

    @classmethod
    def load(cls, name=MODEL_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            from google.colab import userdata
            from huggingface_hub import login
            login(userdata.get("HF_TOKEN").strip())
        except Exception as e:
            print("HF_TOKEN okunamadı (Qwen için sorun değil):", type(e).__name__)
        tok = AutoTokenizer.from_pretrained(name)
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")
        devs = {str(p.device) for p in model.parameters()}
        print("Parametre cihazları:", devs, "| GPU belleği (GB):", round(torch.cuda.memory_allocated() / 1e9, 1))
        assert devs == {"cuda:0"}, "Model tamamen GPU'da değil, deneye geçmeyin!"
        print("GPU adı:", torch.cuda.get_device_name(0))
        return cls(model, tok)

    def chat(self, system, user, max_new=64):
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_in = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        gen = out.sequences[:, n_in:]
        lp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0].float().cpu().tolist()
        ids = gen[0].tolist()
        return {"text": self.tok.decode(gen[0], skip_special_tokens=True).strip(), "lp": lp,
                "toks": [self.tok.decode([i]) for i in ids], "s": time.time() - t0}
