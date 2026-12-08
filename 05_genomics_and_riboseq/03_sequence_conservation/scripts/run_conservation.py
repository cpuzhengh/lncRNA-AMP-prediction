#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fresh conservation workflow for the 50-peptide / 61-locus project.

Reads only the current rerun mapping tables plus GENCODE v47/GRCh38. It does
not call the project's legacy analysis scripts. Missing UCSC chain/2bit assets
are downloaded into this module's references directory. phyloP values are
queried from the UCSC Genome Browser API.

Run from the project root:
  python3 05_genomics_and_riboseq/03_sequence_conservation/scripts/run_conservation.py

Dependencies: Python 3, pandas, numpy, scipy, matplotlib, UCSC liftOver executable. Internet access is needed for
missing references and phyloP API queries.
"""
from __future__ import annotations
import csv, gzip, json, math, os, random, re, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

SEED = 42
N_NULL = 15
MIN_MATCH = 0.5
SPECIES = {
    "chimpanzee": ("PanTro6", "panTro6"),
    "macaque": ("RheMac10", "rheMac10"),
    "dog": ("CanFam6", "canFam6"),
    "cow": ("BosTau9", "bosTau9"),
    "mouse": ("Mm39", "mm39"),
    "chicken": ("GalGal6", "galGal6"),
    "zebrafish": ("DanRer11", "danRer11"),
}

SCRIPT = Path(__file__).resolve()
MODULE = SCRIPT.parents[1]
ROOT = MODULE.parent.parent
INPUTS = MODULE / "inputs"
OUT = MODULE / "outputs"
REFS = MODULE / "references"
CHAIN_DIR = REFS / "chains"
MATCH_TSV = MODULE / "inputs/peptide_genomic_matches_50.tsv"
SEG_TSV = MODULE / "inputs/peptide_genomic_segments_50.tsv"
LOCUS_CSV = MODULE / "inputs/transcript_coordinates_50.csv"
RIBO_DIR = MODULE.parent / "04_riboseq"
REF = Path(os.environ.get("AMP_LNCRNA_REFERENCE_DIR", Path(os.environ.get("AMP_LNCRNA_RIBOSEQ_DIR", RIBO_DIR)) / "ref")).expanduser().resolve()
GTF = REF / "gencode.v47.annotation.gtf"
GENOME = REF / "GRCh38.primary_assembly.genome.fa"
FAI = Path(str(GENOME) + ".fai")
EXISTING_TWOBITS = Path(os.environ.get("AMP_LNCRNA_TWOBIT_DIR", REFS)).expanduser().resolve()

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
AA_VALID = set("ACDEFGHIKLMNPQRSTVWY")
random.seed(SEED)


def revcomp(s): return s.translate(COMP)[::-1]


def parse_gtf_attrs(s):
    return dict(re.findall(r'([\w]+) "([^"]*)"', s))


class FaiReader:
    def __init__(self, fasta, fai):
        if not fai.exists():
            raise FileNotFoundError(f"Missing FASTA index {fai}; run samtools faidx {fasta}")
        self.fh = fasta.open("rb")
        self.idx = {}
        for line in fai.read_text().splitlines():
            n, l, off, lb, lw = line.split("\t")[:5]
            self.idx[n] = (int(l), int(off), int(lb), int(lw))

    def fetch(self, chrom, start, end):
        c = chrom if chrom in self.idx else (chrom[3:] if chrom.startswith("chr") else "chr"+chrom)
        if c not in self.idx: raise KeyError(f"Chromosome {chrom} missing from reference FASTA index")
        length, off, lb, lw = self.idx[c]
        if start < 0 or end > length or start >= end: raise ValueError(f"Bad interval {chrom}:{start}-{end}")
        out, p = bytearray(), start
        while p < end:
            col = p % lb; take = min(end-p, lb-col)
            self.fh.seek(off + (p // lb)*lw + col)
            out.extend(self.fh.read(take)); p += take
        return out.decode("ascii").upper()

    def close(self): self.fh.close()


def fetch_url(url, timeout=120):
    req = Request(url, headers={"User-Agent": "AMP-lncRNA-conservation-rerun/1.0"})
    with urlopen(req, timeout=timeout) as r: return r.read()


def ensure_assets():
    REFS.mkdir(parents=True, exist_ok=True)
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    liftover = shutil.which("liftOver")
    if not liftover:
        candidate = CHAIN_DIR / "liftOver"
        if candidate.is_file():
            liftover = str(candidate)
    install_help = "Install ucsc-liftover from Bioconda in the active environment."
    if not liftover:
        raise RuntimeError(install_help)
    try:
        probe = subprocess.run([liftover], capture_output=True, text=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot start {liftover}: {exc}. {install_help}") from exc
    # UCSC liftOver may exit nonzero when printing usage without arguments.
    diagnostic = probe.stdout + probe.stderr
    if "oldFile" not in diagnostic or "map.chain" not in diagnostic:
        raise RuntimeError(f"Cannot use {liftover}: {diagnostic.strip()}. {install_help}")
    print(f"Using liftOver: {liftover}", flush=True)
    twofa = shutil.which("twoBitToFa")
    if not twofa:
        raise RuntimeError("Install ucsc-twobittofa from Bioconda in the active environment.")
    print(f"Using twoBitToFa: {twofa}", flush=True)
    twobits = {}
    # Reuse existing project 2bit assets without copying; download only missing assemblies.
    for _, genome in SPECIES.values():
        local = REFS / f"{genome}.2bit"
        existing = EXISTING_TWOBITS / f"{genome}.2bit"
        if local.exists():
            twobits[genome] = local
        elif existing.exists():
            twobits[genome] = existing
        else:
            print(f"Downloading UCSC {genome}.2bit", flush=True)
            urlretrieve(f"https://hgdownload.soe.ucsc.edu/goldenPath/{genome}/bigZips/{genome}.2bit", local)
            twobits[genome] = local
    for label, (assembly, _) in SPECIES.items():
        chain_gz = CHAIN_DIR / f"hg38To{assembly}.over.chain.gz"
        chain = CHAIN_DIR / f"hg38To{assembly}.over.chain"
        if not chain.exists():
            if not chain_gz.exists():
                print(f"Downloading chain hg38To{assembly}", flush=True)
                urlretrieve(f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/{chain_gz.name}", chain_gz)
            with gzip.open(chain_gz, "rb") as a, chain.open("wb") as b: shutil.copyfileobj(a, b)
    return liftover, twofa, twobits


def load_gtf():
    tx_meta, exons = {}, defaultdict(list)
    with GTF.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"): continue
            c = line.rstrip("\n").split("\t")
            if len(c) != 9: continue
            a = parse_gtf_attrs(c[8]); tx = a.get("transcript_id", "")
            if not tx: continue
            gid = a.get("gene_id", "").split(".")[0]
            if c[2] == "transcript": tx_meta[tx] = (gid, c[6])
            elif c[2] == "exon":
                exons[tx].append({"chrom": c[0], "start": int(c[3])-1, "end": int(c[4]),
                                  "strand": c[6], "gene": gid, "tx": tx})
    for tx, es in exons.items(): es.sort(key=lambda x: x["start"], reverse=(es[0]["strand"] == "-"))
    return tx_meta, exons


def build_and_liftover_exons(matches, tx_meta, exons, liftover):
    txs = sorted({r["ENST"] for r in matches if r["ENST"] in exons})
    rows = []
    for tx in txs:
        for i, e in enumerate(exons[tx]):
            name = f"{e['gene']}|{tx}|{i}"
            rows.append((e["chrom"], e["start"], e["end"], name, 0, e["strand"]))
    bed = OUT / "intermediate/exons_hg38.bed"; bed.parent.mkdir(parents=True, exist_ok=True)
    with bed.open("w") as f:
        for r in rows: f.write("\t".join(map(str, r))+"\n")
    mapped = {}
    for label, (assembly, _) in SPECIES.items():
        chain = CHAIN_DIR / f"hg38To{assembly}.over.chain"
        dest = OUT / f"intermediate/exons_{label}.bed"
        unmapped = OUT / "intermediate" / f"unmapped_{label}.bed"
        subprocess.run([liftover, f"-minMatch={MIN_MATCH}", str(bed), str(chain), str(dest), str(unmapped)], check=True)
        mapped[label] = dest
    h = pd.read_csv(bed, sep="\t", header=None, names=["chrom","start","end","name","score","strand"])
    total = h.assign(gene=h.name.str.split("|").str[0]).groupby("gene").name.nunique()
    matrix = pd.DataFrame(index=sorted(total.index)); matrix.index.name="ENSG"
    for label, path in mapped.items():
        m = pd.read_csv(path, sep="\t", header=None, names=["chrom","start","end","name","score","strand"])
        n = m.assign(gene=m.name.str.split("|").str[0]).groupby("gene").name.nunique()
        matrix[label] = (n.reindex(matrix.index).fillna(0) / total.reindex(matrix.index)).round(4)
    matrix.to_csv(OUT / "exon_retention_matrix.tsv", sep="\t")
    h.to_csv(OUT / "intermediate/exons_hg38.tsv", sep="\t", index=False)
    return h, mapped


def twobit_seq(twofa, twobit, chrom, start, end):
    result = subprocess.run(
        [str(twofa), f"-seq={chrom}", f"-start={start}", f"-end={end}", str(twobit), "stdout"],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"{twofa} failed for {twobit.name} {chrom}:{start}-{end} "
            f"(exit {result.returncode}): {result.stderr.strip() or result.stdout.strip()}"
        )
    sequence = "".join(line for line in result.stdout.splitlines() if not line.startswith(">"))
    if len(sequence) != end - start:
        raise RuntimeError(f"Unexpected sequence length for {twobit.name} {chrom}:{start}-{end}")
    return sequence.upper()


def best_identity(query, target, k=6, slack=4, max_hits=60):
    """Seeded ungapped local percent identity; target searched in both orientations."""
    if not query or len(query) < k or not target: return np.nan
    best = 0.0
    for seq in (target, revcomp(target)):
        for qpos in (0, len(query)//2, len(query)-k):
            seed = query[qpos:qpos+k]
            if len(seed) != k or "N" in seed: continue
            at, hits = 0, 0
            while hits < max_hits:
                i = seq.find(seed, at)
                if i < 0: break
                hits += 1
                for d in range(-slack, slack+1):
                    off = i-qpos+d; lo=max(0,off); hi=min(len(seq),off+len(query))
                    if hi-lo < len(query)-6: continue
                    qlo=lo-off; qhi=qlo+(hi-lo)
                    ident=sum(a==b for a,b in zip(query[qlo:qhi],seq[lo:hi]))/(hi-lo)
                    best=max(best, ident)
                at=i+1
    return round(best, 4)


def get_phylop(chrom, start, end):
    url = f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track=phyloP100way;chrom={chrom};start={start};end={end}"
    for attempt in range(4):
        try:
            data = json.loads(fetch_url(url, timeout=90))
            vals=[]
            for item in data.get("phyloP100way", []):
                v=item.get("value", item.get("max"))
                if v is not None: vals.append(float(v))
            return vals
        except Exception:
            if attempt == 3: return []
            time.sleep(2*(attempt+1))


def main():
    for p in (MATCH_TSV, SEG_TSV, LOCUS_CSV, GTF, GENOME, FAI):
        if not p.exists(): raise FileNotFoundError(p)
    OUT.mkdir(parents=True, exist_ok=True)
    matches = list(csv.DictReader(MATCH_TSV.open(encoding="utf-8-sig"), delimiter="\t"))
    matches = [r for r in matches if r.get("genome_translation_verified", "").lower()=="true"]
    loci_df = pd.read_csv(LOCUS_CSV)
    representative_tx = dict(zip(loci_df["ENSG_base"].astype(str).str.split(".").str[0], loci_df["ENST"].astype(str)))
    tx_support = dict(zip(loci_df["ENSG_base"].astype(str).str.split(".").str[0],
                          pd.to_numeric(loci_df["n_transcripts_hit"], errors="coerce").fillna(0)))
    segments = list(csv.DictReader(SEG_TSV.open(encoding="utf-8-sig"), delimiter="\t"))
    tx_meta, exons = load_gtf()
    liftover, twofa, twobits = ensure_assets()
    exon_hg, exon_maps = build_and_liftover_exons(matches, tx_meta, exons, liftover)
    genome = FaiReader(GENOME, FAI)
    segment_index = defaultdict(list)
    for s in segments:
        k=(s["peptide"], s["ENSG"].split(".")[0], s["ENST"])
        segment_index[k].append(s)
    for v in segment_index.values(): v.sort(key=lambda r:int(r["segment_index"]))

    # Keep one sense-frame representative region per peptide sequence. Sense
    # means the hit strand agrees with the GTF transcript's annotated strand.
    sense_by_peptide=defaultdict(list)
    for r in matches:
        tx=r["ENST"]; gid=r["ENSG"].split(".")[0]
        strand=tx_meta.get(tx, (None,None))[1]
        if not strand or r["strand"] != strand: continue
        segs=segment_index.get((r["peptide"],gid,tx), [])
        if not segs: continue
        sense_by_peptide[r["peptide"]].append((r,segs))
    chosen={}
    selection_rows=[]
    for peptide, candidates in sense_by_peptide.items():
        # One locus per unique peptide: prefer the gene with the strongest
        # transcript support, then its representative transcript when present.
        candidates.sort(key=lambda z:(-tx_support.get(z[0]["ENSG"].split(".")[0],0),
                                      z[0]["ENSG"],
                                      z[0]["ENST"] != representative_tx.get(z[0]["ENSG"].split(".")[0],""),
                                      z[0]["ENST"]))
        chosen[peptide]=candidates[0]
        selection_rows.append({"peptide":peptide,"selected_ENSG":candidates[0][0]["ENSG"],
                               "selected_ENST":candidates[0][0]["ENST"],
                               "n_sense_loci_candidates":len({x[0]["ENSG"].split(".")[0] for x in candidates}),
                               "selection_rule":"highest transcript support; then representative ENST if available"})
    pd.DataFrame(selection_rows).sort_values("peptide").to_csv(OUT/"peptide_region_selection.tsv",sep="\t",index=False)

    identity_rows=[]; null_rows=[]; phy_rows=[]
    for peptide,(r,segs) in sorted(chosen.items()):
        gid=r["ENSG"].split(".")[0]; tx=r["ENST"]; strand=r["strand"]
        human_parts=[]; touched=[]
        for s in segs:
            a=int(s["start_1based"])-1; b=int(s["end_1based_inclusive"])
            seq=genome.fetch(s["chrom"],a,b)
            human_parts.append(seq if strand=="+" else revcomp(seq))
            for ex in exons.get(tx,[]):
                if ex["start"] < b and ex["end"] > a and ex not in touched: touched.append(ex)
        query="".join(human_parts)
        touched.sort(key=lambda e: exons[tx].index(e))
        if len(query) != len(peptide)*3:
            raise ValueError(f"Coding sequence length mismatch for {peptide}: {len(query)} vs {len(peptide)*3}")
        host="".join(genome.fetch(e["chrom"],e["start"],e["end"]) if strand=="+" else revcomp(genome.fetch(e["chrom"],e["start"],e["end"])) for e in touched)
        real={"peptide":peptide,"ENSG":gid,"ENST":tx,"chrom":r["chrom"],"strand":strand,"n_segments":len(segs)}
        null={"peptide":peptide,"ENSG":gid,"ENST":tx}
        phy_pep=[]; phy_host=[]
        for s in segs:
            vals=get_phylop(s["chrom"],int(s["start_1based"])-1,int(s["end_1based_inclusive"]))
            phy_pep.extend(vals); time.sleep(0.12)
        for sp,(assembly,genome_name) in SPECIES.items():
            tb=twobits[genome_name]
            target_parts=[]; possible=True
            for e in touched:
                exon_name=f"{gid}|{tx}|{exons[tx].index(e)}"
                mapped=exon_maps[sp]
                m=pd.read_csv(mapped,sep="\t",header=None,names=["chrom","start","end","name","score","strand"])
                hit=m[m.name==exon_name]
                if hit.empty: possible=False; break
                # A lifted exon may split into several target blocks. Rejoin
                # all blocks in target transcript orientation instead of silently
                # discarding all but the first block.
                orient=str(hit.iloc[0].strand)
                hit=hit.sort_values("start",ascending=(orient=="+"))
                for _,z in hit.iterrows():
                    tseq=twobit_seq(twofa,tb,str(z.chrom),int(z.start),int(z.end))
                    target_parts.append(tseq if z.strand=="+" else revcomp(tseq))
            target="".join(target_parts) if possible else ""
            score=best_identity(query,target) if target else np.nan
            real[sp]=score
            null_scores=[]
            if len(host)>=len(query) and target:
                for _ in range(N_NULL):
                    i=random.randint(0,len(host)-len(query))
                    null_scores.append(best_identity(host[i:i+len(query)],target))
            null[sp]=round(float(np.nanmedian(null_scores)),4) if null_scores else np.nan
        if phy_pep:
            # Background is the mean phyloP across the host exon(s) carrying the region.
            for e in touched:
                phy_host.extend(get_phylop(e["chrom"],e["start"],e["end"]))
                time.sleep(0.12)
        phy_rows.append({"peptide":peptide,"ENSG":gid,"ENST":tx,"n_segments":len(segs),
                         "peptide_phyloP_mean":float(np.mean(phy_pep)) if phy_pep else np.nan,
                         "host_exon_phyloP_mean":float(np.mean(phy_host)) if phy_host else np.nan,
                         "n_peptide_bases":len(phy_pep),"n_host_exon_bases":len(phy_host)})
        identity_rows.append(real); null_rows.append(null)
        print(f"processed {peptide}",flush=True)
    genome.close()

    pd.DataFrame(identity_rows).to_csv(OUT/"peptide_region_identity.tsv",sep="\t",index=False)
    pd.DataFrame(null_rows).to_csv(OUT/"peptide_region_null_identity.tsv",sep="\t",index=False)
    pd.DataFrame(phy_rows).to_csv(OUT/"peptide_phyloP_host_background.tsv",sep="\t",index=False)
    paired_stats=[]
    ids=pd.DataFrame(identity_rows); nul=pd.DataFrame(null_rows); species=list(SPECIES)
    for sp in species:
        pair=pd.concat([ids[sp],nul[sp]],axis=1,keys=["observed","null"]).dropna()
        pvalue=float(wilcoxon(pair.observed,pair.null).pvalue) if len(pair) and (pair.observed!=pair.null).any() else np.nan
        paired_stats.append({"species":sp,"n_pairs":len(pair),"observed_median":pair.observed.median() if len(pair) else np.nan,
                             "null_median":pair.null.median() if len(pair) else np.nan,"wilcoxon_p_two_sided":pvalue})
    pd.DataFrame(paired_stats).to_csv(OUT/"identity_null_paired_stats.tsv",sep="\t",index=False)
    ph=pd.DataFrame(phy_rows).dropna(subset=["peptide_phyloP_mean","host_exon_phyloP_mean"])
    ph_p=float(wilcoxon(ph.peptide_phyloP_mean,ph.host_exon_phyloP_mean).pvalue) if len(ph) and (ph.peptide_phyloP_mean!=ph.host_exon_phyloP_mean).any() else np.nan
    pd.DataFrame([{"n_pairs":len(ph),"peptide_region_median":ph.peptide_phyloP_mean.median() if len(ph) else np.nan,
                   "host_exon_median":ph.host_exon_phyloP_mean.median() if len(ph) else np.nan,
                   "wilcoxon_p_two_sided":ph_p}]).to_csv(OUT/"phyloP_paired_stats.tsv",sep="\t",index=False)
    # Three compact figures: exon retention, real-vs-null identity, and paired phyloP.
    mat=pd.read_csv(OUT/"exon_retention_matrix.tsv",sep="\t",index_col=0)
    fig,ax=plt.subplots(figsize=(10,12)); im=ax.imshow(mat.fillna(0).values,aspect="auto",vmin=0,vmax=1,cmap="viridis")
    ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index,fontsize=5.5)
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns,rotation=45,ha="right")
    ax.set_title("GENCODE v47 matched-transcript exon retention across species")
    fig.colorbar(im,ax=ax,label="Mapped exon fraction"); fig.tight_layout(); fig.savefig(OUT/"Fig_conservation_exon_retention.png",dpi=300); fig.savefig(OUT/"Fig_conservation_exon_retention.pdf"); fig.savefig(OUT/"Fig_conservation_exon_retention.svg"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(species))
    for i,sp in enumerate(species):
        a=ids[sp].dropna().to_numpy(); b=nul[sp].dropna().to_numpy()
        ax.scatter(np.full(len(a),i-.12),a,s=18,alpha=.7,label="Observed" if i==0 else None)
        ax.scatter(np.full(len(b),i+.12),b,s=18,alpha=.7,marker="x",label="Same-exon null" if i==0 else None)
        if len(a): ax.hlines(np.nanmedian(a),i-.22,i-.02,color="#1f77b4",lw=2)
        if len(b): ax.hlines(np.nanmedian(b),i+.02,i+.22,color="#ff7f0e",lw=2)
    ax.set_xticks(x); ax.set_xticklabels(species,rotation=30,ha="right"); ax.set_ylim(0,1.02)
    ax.set_ylabel("Maximum local nucleotide identity"); ax.set_title("Peptide-encoding regions vs same-host-exon random windows")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/"Fig_peptide_identity_vs_null.png",dpi=300); fig.savefig(OUT/"Fig_peptide_identity_vs_null.pdf"); fig.savefig(OUT/"Fig_peptide_identity_vs_null.svg"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    for _,z in ph.iterrows(): ax.plot([0,1],[z.peptide_phyloP_mean,z.host_exon_phyloP_mean],color="#888",alpha=.35,lw=.7)
    if len(ph):
        ax.scatter(np.zeros(len(ph)),ph.peptide_phyloP_mean,s=20,label="Peptide region")
        ax.scatter(np.ones(len(ph)),ph.host_exon_phyloP_mean,s=20,label="Host exon(s)")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Peptide region","Host exon background"]); ax.set_ylabel("Mean phyloP100way")
    ax.set_title("phyloP conservation: peptide regions vs host exons"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT/"Fig_peptide_phyloP_vs_host_exon.png",dpi=300); fig.savefig(OUT/"Fig_peptide_phyloP_vs_host_exon.pdf"); fig.savefig(OUT/"Fig_peptide_phyloP_vs_host_exon.svg"); plt.close(fig)
    (OUT/"run_summary.txt").write_text(
        f"Input verified mapping rows: {len(matches)}\nUnique sense-frame peptide regions analyzed: {len(identity_rows)}\n"
        f"Loci with matched transcripts: {mat.shape[0]}\nSpecies: {', '.join(SPECIES)}\n"
        f"Same-exon random windows per peptide/species: {N_NULL}\nRandom seed: {SEED}\n"
        f"phyloP valid peptide/host pairs: {len(ph)}; median peptide={ph.peptide_phyloP_mean.median() if len(ph) else 'NA'}; median host exon={ph.host_exon_phyloP_mean.median() if len(ph) else 'NA'}; paired Wilcoxon p={ph_p}\n"
        "Interpretation: sequence conservation metrics do not establish translation or antimicrobial activity.\n",
        encoding="utf-8")
    print(f"Done. Results and figures: {OUT}")


if __name__ == "__main__":
    try: main()
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); raise
