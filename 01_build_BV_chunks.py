from transformers import AutoTokenizer
from lxml import etree
import json

NS = {"akn": "http://docs.oasis-open.org/legaldocml/ns/akn/3.0"}

def clean_text(s: str) -> str:
    return " ".join(s.split())

def itertext_clean(el) -> str:
    if el is None:
        return ""
    return clean_text(" ".join(el.itertext()))

def extract_articles(xml_path: str):
    tree = etree.parse(xml_path)
    root = tree.getroot()

    articles = []
    for art in root.xpath(".//akn:article", namespaces=NS):
        art_id = art.get("eId", "")
        num = itertext_clean(art.find(".//akn:num", namespaces=NS))
        heading = itertext_clean(art.find(".//akn:heading", namespaces=NS))

        # Prefer paragraph structure; fall back to all <p> if needed
        paragraphs = art.xpath(".//akn:paragraph", namespaces=NS)
        if paragraphs:
            units = []
            for par in paragraphs:
                # Most content is in <p> inside <paragraph>
                ps = par.xpath(".//akn:p", namespaces=NS)
                txt = " ".join(itertext_clean(p) for p in ps if itertext_clean(p))
                if txt:
                    units.append(txt)
        else:
            # Some acts may encode text directly as <p>
            ps = art.xpath(".//akn:p", namespaces=NS)
            units = [itertext_clean(p) for p in ps if itertext_clean(p)]

        # Keep only non-empty units
        units = [u for u in units if u]

        articles.append({
            "article_id": art_id,
            "article_num": num,
            "heading": heading,
            "units": units,  # atomic units (typically Absätze)
        })

    return articles


def build_chunks(articles, tokenizer_name="deepset/gelectra-base-germanquad",
                 max_context_tokens=320, overlap_tokens=50):
    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    chunks = []
    for art in articles:
        units = art["units"]
        if not units:
            continue

        current_units = []
        current_tokens = 0
        start_idx = 0

        def units_token_len(text: str) -> int:
            # Count context tokens only
            return len(tok.encode(text, add_special_tokens=False))

        i = 0
        while i < len(units):
            u = units[i]
            u_len = units_token_len(u)

            # If a single unit is longer than max, hard-split it (rare in BV, but possible)
            if u_len > max_context_tokens:
                # Flush existing
                if current_units:
                    chunk_text = " ".join(current_units)
                    chunks.append({
                        "article_id": art["article_id"],
                        "article_num": art["article_num"],
                        "heading": art["heading"],
                        "unit_start": start_idx,
                        "unit_end": i - 1,
                        "text": chunk_text,
                    })
                    current_units, current_tokens = [], 0

                # Hard split this unit by tokens
                ids = tok.encode(u, add_special_tokens=False)
                step = max_context_tokens - overlap_tokens
                for j in range(0, len(ids), step):
                    window = ids[j:j+max_context_tokens]
                    chunk_text = tok.decode(window)
                    chunks.append({
                        "article_id": art["article_id"],
                        "article_num": art["article_num"],
                        "heading": art["heading"],
                        "unit_start": i,
                        "unit_end": i,
                        "text": clean_text(chunk_text),
                    })
                i += 1
                start_idx = i
                continue

            # Try to add unit
            if current_tokens + u_len <= max_context_tokens:
                if not current_units:
                    start_idx = i
                current_units.append(u)
                current_tokens += u_len
                i += 1
            else:
                # Flush current chunk
                chunk_text = " ".join(current_units)
                chunks.append({
                    "article_id": art["article_id"],
                    "article_num": art["article_num"],
                    "heading": art["heading"],
                    "unit_start": start_idx,
                    "unit_end": i - 1,
                    "text": chunk_text,
                })

                # Create overlap: keep last overlap_tokens from previous chunk
                # implemented approximately by removing units from the front until token count <= overlap_tokens
                if overlap_tokens > 0:
                    # Keep a suffix of units whose token length is about overlap_tokens
                    suffix = []
                    suffix_tokens = 0
                    for uu in reversed(current_units):
                        uu_len = units_token_len(uu)
                        if suffix_tokens + uu_len > overlap_tokens:
                            break
                        suffix.append(uu)
                        suffix_tokens += uu_len
                    suffix = list(reversed(suffix))
                else:
                    suffix, suffix_tokens = [], 0

                current_units = suffix
                current_tokens = suffix_tokens

        # Flush remainder
        if current_units:
            chunk_text = " ".join(current_units)
            chunks.append({
                "article_id": art["article_id"],
                "article_num": art["article_num"],
                "heading": art["heading"],
                "unit_start": start_idx,
                "unit_end": len(units) - 1,
                "text": chunk_text,
            })

    return chunks


articles = extract_articles("BV.xml")

chunks = build_chunks(articles)

print("Articles:", len(articles))
print("Chunks:", len(chunks))
print("Example chunk:", chunks[120]["article_num"], chunks[120]["heading"], chunks[120]["text"][:200], "...")

with open("BV_chunks.jsonl", "w", encoding="utf-8") as outfile:
    for ch in chunks:
        outfile.write(json.dumps(ch, ensure_ascii=False) + "\n")