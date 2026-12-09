"""
01_collect_data.py  --  DSC8203 Part A, Q2: reproducible data collection
Sources (both free, public, legal to use with attribution):
  1. openFDA Drug Adverse Event API  -> structured data (AccessNos_raw.csv)
  2. PubMed E-utilities               -> text abstracts   (AccessNos_text.csv)
Link between the two: drug name.
Run:  pip install requests pandas
      python 01_collect_data.py
"""
import hashlib, time, datetime, xml.etree.ElementTree as ET
import requests, pandas as pd

ACCESS_NOS = "B40341_B35396"         
SEED = 42
COLLECTION_DATE = datetime.date.today().isoformat()

# 12 drugs (generic names). Several drugs = repeated entities -> GroupKFold in Part B.
DRUGS = ["artemether", "dolutegravir", "efavirenz", "tenofovir", "isoniazid",
         "rifampicin", "amoxicillin", "metformin", "acetaminophen",
         "ibuprofen", "ciprofloxacin", "amlodipine"]
PER_DRUG = 700                        # 12 x 700 = ~8,400 reports before cleaning
FDA = "https://api.fda.gov/drug/event.json"


def fetch_drug(drug, n=PER_DRUG):
    rows, skip = [], 0
    while len(rows) < n:
        q = {"search": f'patient.drug.openfda.generic_name:"{drug}" AND receivedate:[2018-01-01 TO 2024-12-31]',
             "limit": 100, "skip": skip}
        r = requests.get(FDA, params=q, timeout=60)
        if r.status_code != 200:
            print(drug, "stopped at", skip, r.status_code); break
        res = r.json().get("results", [])
        if not res: break
        for rep in res:
            p = rep.get("patient", {})
            drugs = p.get("drug", [])
            first = drugs[0] if drugs else {}
            rows.append({
                # data minimisation: only a hashed report id is kept, no free text / names
                "report_id": hashlib.sha256(rep.get("safetyreportid", "").encode()).hexdigest()[:12],
                "drug": drug,
                "receive_date": rep.get("receivedate"),
                "serious": int(rep.get("serious", 0)),            # OUTCOME (1 = serious)
                "n_reactions": len(p.get("reaction", [])),         # count variable
                "n_drugs": len(drugs),
                "patient_age": p.get("patientonsetage"),
                "age_unit": p.get("patientonsetageunit"),
                "patient_sex": p.get("patientsex"),
                "patient_weight": p.get("patientweight"),
                "country": rep.get("occurcountry"),
                "reporter_type": (rep.get("primarysource") or {}).get("qualification"),
                "route": first.get("drugadministrationroute"),
                "drug_indication": first.get("drugindication"),
                "first_reaction": (p.get("reaction") or [{}])[0].get("reactionmeddrapt"),
            })
        skip += 100
        time.sleep(0.3)
    return rows[:n]


def fetch_pubmed(drug, n=40):
    term = f'{drug}[Title/Abstract] AND (adverse OR safety OR toxicity) AND hasabstract'
    ids = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                       params={"db": "pubmed", "term": term, "retmax": n, "sort": "date", "retmode": "json"},
                       timeout=60).json()["esearchresult"]["idlist"]
    if not ids: return []
    xml = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                       params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}, timeout=90).text
    out = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = art.findtext(".//PMID")
        title = art.findtext(".//ArticleTitle") or ""
        abst = " ".join("".join(t.itertext()) for t in art.findall(".//AbstractText"))
        year = art.findtext(".//PubDate/Year")
        out.append({"pmid": pmid, "drug": drug, "year": year, "title": title, "abstract": abst})
    time.sleep(0.5)
    return out


if __name__ == "__main__":
    struct = [r for d in DRUGS for r in fetch_drug(d)]
    pd.DataFrame(struct).to_csv(f"{ACCESS_NOS}_raw.csv", index=False)
    texts = [r for d in DRUGS for r in fetch_pubmed(d)]
    tdf = pd.DataFrame(texts).drop_duplicates("pmid")
    tdf.to_csv(f"{ACCESS_NOS}_text.csv", index=False)
    print(f"raw rows: {len(struct)} | text docs: {len(tdf)} | collected {COLLECTION_DATE}")
    print("Record these in your README: sources, date, seed =", SEED)
