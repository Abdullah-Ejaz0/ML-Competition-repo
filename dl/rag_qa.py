"""Document Q&A (RAG), chat-with-your-docs, and summarisation — fully LOCAL (no API key, works offline after download).

Documents: a folder of .txt / .md / .pdf / .csv files (--docs data/docs) or a CSV text column (--csv x.csv --text body).
  python dl/rag_qa.py index --docs data/docs --encoder bge_small               # chunk + embed + FAISS index
  python dl/rag_qa.py ask --q "What is the refund policy?" --mode extractive   # exact span from the best passage
  python dl/rag_qa.py ask --q "..." --mode generate --llm qwen_0.5b            # LLM answer grounded in passages
  python dl/rag_qa.py eval --qa data/qa.csv                                    # question,answer columns
  python dl/rag_qa.py summarize --file report.txt --llm qwen_1.5b

Retrieval: sentence-transformer embeddings (bge / e5 multilingual incl. Urdu) + cosine (FAISS inner product),
optional BM25-style keyword boost (hybrid). Answering: extractive QA model (returns a quoted span + score; can say
"not found") or a small instruct LLM prompted ONLY with retrieved passages and asked to cite them.
Eval: retrieval hit@k (answer text in a retrieved chunk), extractive exact-match / token F1.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
ENCODERS = {"bge_small": "BAAI/bge-small-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
            "e5_small": "intfloat/multilingual-e5-small", "e5_base": "intfloat/multilingual-e5-base"}
QA_MODELS = {"distilbert_squad": "distilbert-base-cased-distilled-squad", "roberta_squad2": "deepset/roberta-base-squad2"}
LLMS = {"qwen_0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "qwen_1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}


# ------------------------------------------------------------------ loading + chunking
def read_docs(a) -> list[dict]:
    docs = []
    if a.csv:
        import pandas as pd
        df = pd.read_csv(a.csv)
        for i, t in enumerate(df[a.text].astype(str)):
            docs.append({"source": f"{Path(a.csv).name}#{i}", "text": t})
        return docs
    for p in sorted(Path(a.docs).rglob("*")):
        if p.suffix.lower() in (".txt", ".md"):
            docs.append({"source": p.name, "text": p.read_text(encoding="utf-8", errors="ignore")})
        elif p.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(p))
            for n in range(len(pdf)):
                docs.append({"source": f"{p.name} p.{n + 1}", "text": pdf[n].get_textpage().get_text_range()})
        elif p.suffix.lower() == ".csv":
            import pandas as pd
            df = pd.read_csv(p)
            col = df.select_dtypes("object").columns[0]
            docs += [{"source": f"{p.name}#{i}", "text": str(t)} for i, t in enumerate(df[col])]
    return docs


def chunk(docs, size=180, overlap=40) -> list[dict]:
    """~size-word windows with overlap (keeps answers that straddle a boundary retrievable)."""
    out = []
    for d in docs:
        words = re.sub(r"\s+", " ", d["text"]).strip().split(" ")
        if not words or words == [""]:
            continue
        step = max(1, size - overlap)
        for s in range(0, max(1, len(words) - overlap), step):
            out.append({"source": d["source"], "text": " ".join(words[s:s + size])})
    return out


def _tok(t):
    return re.findall(r"\w+", t.lower())


# ------------------------------------------------------------------ index
def build_index(a):
    import faiss
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    chunks = chunk(read_docs(a), a.chunk_words, a.overlap)
    if not chunks:
        raise SystemExit("No text found in the documents.")
    name = ENCODERS.get(a.encoder, a.encoder)
    prefix = "passage: " if "e5" in name else ""
    E = SentenceTransformer(name).encode([prefix + c["text"] for c in chunks], batch_size=64,
                                         normalize_embeddings=True, show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(E.shape[1])
    index.add(E)
    faiss.write_index(index, str(ART / "rag.faiss"))
    df = Counter(w for c in chunks for w in set(_tok(c["text"])))
    json.dump({"encoder": name, "chunks": chunks, "df": df, "n": len(chunks)}, open(ART / "rag_store.json", "w"))
    print(f"indexed {len(chunks)} chunks with {name} in {time.time() - t0:.0f}s -> artifacts/rag.faiss")


class RAG:
    def __init__(self, qa_model="distilbert_squad", llm="qwen_0.5b", need_index=True):
        self.qa_name, self.llm_name = QA_MODELS.get(qa_model, qa_model), LLMS.get(llm, llm)
        self._qa = self._llm = None
        if not need_index:  # summarisation only
            return
        import faiss
        from sentence_transformers import SentenceTransformer
        if not (ART / "rag.faiss").exists():
            raise FileNotFoundError("No index. Run: python dl/rag_qa.py index --docs data/docs")
        self.store = json.load(open(ART / "rag_store.json"))
        self.chunks, self.idf_n = self.store["chunks"], self.store["n"]
        self.index = faiss.read_index(str(ART / "rag.faiss"))
        self.enc = SentenceTransformer(self.store["encoder"])
        self.qprefix = "query: " if "e5" in self.store["encoder"] else ""

    def retrieve(self, q: str, k=5, hybrid=0.3) -> list[dict]:
        e = self.enc.encode([self.qprefix + q], normalize_embeddings=True).astype("float32")
        sims, ids = self.index.search(e, min(len(self.chunks), max(k * 4, 20)))
        qt = set(_tok(q))
        res = []
        for s, i in zip(sims[0], ids[0]):
            c = self.chunks[i]
            kw = sum(np.log(1 + self.idf_n / (1 + self.store["df"].get(w, 0))) for w in qt & set(_tok(c["text"])))
            res.append({**c, "dense": float(s), "score": float(s) + hybrid * kw / (1 + len(qt))})
        return sorted(res, key=lambda r: -r["score"])[:k]

    def _span(self, q: str, context: str, max_answer_tokens=40) -> dict:
        """Extractive QA without the (removed in transformers 5) pipeline: best start<=end span by start+end logits,
        over sliding windows of the context; score = softmax probability of that span."""
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        if self._qa is None:
            tok = AutoTokenizer.from_pretrained(self.qa_name)
            model = AutoModelForQuestionAnswering.from_pretrained(self.qa_name).to("cuda" if _cuda() else "cpu").eval()
            self._qa = (tok, model)
        tok, model = self._qa
        enc = tok(q, context, truncation="only_second", max_length=384, stride=96, return_overflowing_tokens=True,
                  return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        best = {"answer": "", "score": 0.0}
        with torch.no_grad():
            out = model(**{k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")})
        for w in range(enc["input_ids"].shape[0]):
            seq = enc.sequence_ids(w)
            ctx_mask = torch.tensor([s == 1 for s in seq], device=out.start_logits.device)
            s_log = out.start_logits[w].masked_fill(~ctx_mask, -1e9)
            e_log = out.end_logits[w].masked_fill(~ctx_mask, -1e9)
            ps, pe = torch.softmax(s_log, -1), torch.softmax(e_log, -1)
            scores = torch.triu(ps[:, None] * pe[None, :]) - torch.triu(ps[:, None] * pe[None, :], diagonal=max_answer_tokens)
            i, j = divmod(int(scores.argmax()), scores.shape[1])
            sc = float(scores[i, j])
            if sc > best["score"]:
                st, en = int(offsets[w][i][0]), int(offsets[w][j][1])
                best = {"answer": context[st:en].strip(), "score": sc}
        return best

    def extractive(self, q, k=5) -> dict:
        ctx = self.retrieve(q, k)
        best = max((dict(self._span(q, c["text"]), source=c["source"]) for c in ctx), key=lambda r: r["score"])
        return {"answer": best["answer"] if best["score"] > 0.05 else "Not found in the documents.",
                "score": round(float(best["score"]), 4), "source": best["source"], "passages": ctx}

    def _gen(self, messages, max_new_tokens=300) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self._llm is None:
            tok = AutoTokenizer.from_pretrained(self.llm_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.llm_name, dtype=torch.bfloat16 if _cuda() else torch.float32).to("cuda" if _cuda() else "cpu").eval()
            self._llm = (tok, model)
        tok, model = self._llm
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def generate(self, q, k=4) -> dict:
        ctx = self.retrieve(q, k)
        passages = "\n\n".join(f"[{i + 1}] ({c['source']}) {c['text']}" for i, c in enumerate(ctx))
        # one user turn with the instruction AFTER the passages works best for small instruct models
        msgs = [{"role": "user", "content": f"Use ONLY these passages to answer.\n\n{passages}\n\nQuestion: {q}\n"
                                            "Answer in one or two full sentences, then cite the passage number(s) like [1]. "
                                            "If the passages do not contain the answer, say: I don't know."}]
        return {"answer": self._gen(msgs), "passages": ctx, "model": self.llm_name}

    def summarize(self, text: str, words=150) -> str:
        text = " ".join(text.split()[:3000])
        return self._gen([{"role": "user", "content": f"Summarise in at most {words} words, keep key numbers:\n\n{text}"}],
                         max_new_tokens=int(words * 2))


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _norm(t):
    return " ".join(_tok(t))


def evaluate(a):
    import pandas as pd
    qa = pd.read_csv(a.qa)
    rag = RAG(a.qa_model, a.llm)
    hits, em, f1s = [], [], []
    for q, ans in zip(qa[a.q_col].astype(str), qa[a.a_col].astype(str)):
        ctx = rag.retrieve(q, a.k)
        hits.append(any(_norm(ans) in _norm(c["text"]) for c in ctx))
        pred = rag.extractive(q, a.k)["answer"]
        em.append(_norm(pred) == _norm(ans))
        p, g = Counter(_tok(pred)), Counter(_tok(ans))
        ov = sum((p & g).values())
        f1s.append(0.0 if ov == 0 else 2 * ov / (sum(p.values()) + sum(g.values())))
    m = {f"retrieval_hit@{a.k}": float(np.mean(hits)), "exact_match": float(np.mean(em)), "token_f1": float(np.mean(f1s)),
         "n_questions": len(qa), "encoder": rag.store["encoder"], "qa_model": rag.qa_name}
    json.dump(m, open(ART / "rag_metrics.json", "w"), indent=2)
    print(m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "ask", "eval", "summarize"])
    ap.add_argument("--docs", default="data/docs")
    ap.add_argument("--csv")
    ap.add_argument("--text", default="text")
    ap.add_argument("--encoder", default="bge_small")
    ap.add_argument("--chunk_words", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--q")
    ap.add_argument("--mode", default="extractive", choices=["extractive", "generate"])
    ap.add_argument("--qa_model", default="distilbert_squad")
    ap.add_argument("--llm", default="qwen_0.5b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--qa")
    ap.add_argument("--q_col", default="question")
    ap.add_argument("--a_col", default="answer")
    ap.add_argument("--file")
    a = ap.parse_args()
    if a.cmd == "index":
        build_index(a)
    elif a.cmd == "ask":
        r = RAG(a.qa_model, a.llm)
        out = r.extractive(a.q, a.k) if a.mode == "extractive" else r.generate(a.q, a.k)
        print(out["answer"], "\n\nsources:", [p["source"] for p in out["passages"]])
    elif a.cmd == "eval":
        evaluate(a)
    else:
        print(RAG(llm=a.llm, need_index=False).summarize(Path(a.file).read_text(encoding="utf-8", errors="ignore")))
