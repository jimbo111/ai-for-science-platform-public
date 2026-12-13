#!/usr/bin/env python3
"""
AI-for-Science paper collector.

Builds a structured corpus of bibliographic records for papers on AI and machine learning applied
to scientific research, filed under the topic categories in CATEGORIES.

Sources (no API key required):
  - arXiv API            (fresh preprints + abstracts; relevance AND newest-first passes)
  - OpenAlex API         (published literature + citation counts + venues; relevance + 2025+;
                          results are kept only when on topic, see on_topic)
  - Semantic Scholar     (cross-publisher search + abstract backfill for title-only papers;
                          best-effort: a keyless shared pool where 429s are routine)
  - PubMed E-utilities   (biomedical journals; the eight biomedical category prefixes only)
  - bioRxiv / medRxiv    (the last AI4SCI_BIORXIV_DAYS days of life-science preprints, at most
                          AI4SCI_BIORXIV_PAGES pages, keyword-matched to the biomedical categories;
                          the walk prints why it ended)
  - Crossref             (optional, AI4SCI_CROSSREF=1: citation counts for records without one;
                          paced, stops after 3 rate-limited answers in a row)

Env knobs (all validated before any work; a value outside what is listed stops the run, so a typo
never silently changes what runs; flags take 1 to turn on, and 0 or unset for off):
           AI4SCI_SOURCE=all|arxiv,openalex,s2,pubmed,biorxiv  (any case)
           AI4SCI_ONLY_CATS=12,16  category-id prefixes to collect; each must match a category
           AI4SCI_DEADLINE=540     seconds of collection before the run stops making requests
           AI4SCI_PRESLEEP=0       seconds to wait first (rate-limit cool-down; not counted in DEADLINE)
           AI4SCI_OFFLINE=1  AI4SCI_CROSSREF=1  AI4SCI_BIORXIV_PAGES=120
           AI4SCI_QUERIES=papers/branch-queries-2026-11.json   extra [{category, query[, landmark]}]
                                   list to run; every item needs a non-empty query string. Items with
                                   "landmark": true are exact titles of named papers and run as
                                   exact-title lookups on arXiv and OpenAlex (titles already in the
                                   corpus cost no request), the others as keyword queries
           AI4SCI_QUERIES_ONLY=1   run ONLY the extra list (needs AI4SCI_QUERIES)
           AI4SCI_CONTACT=<address>  contact address for the APIs' polite pools (default: none sent)
           AI4SCI_REPAIR_PUBMED=1  re-verify stored PMIDs/DOIs against PubMed, fix or clear wrong ones
                                   and replace abstracts that came with them
           AI4SCI_PRUNE_OFFTOPIC=1 drop stored OpenAlex-only records nothing ties to their category
           AI4SCI_REFILE_RXIV=1    re-derive categories of stored bioRxiv/medRxiv records (at most 2 each)
           AI4SCI_REFETCH_ABSTRACTS=empty|all  re-fetch abstracts by stored identifier (arXiv id,
                                   PMID, bioRxiv/medRxiv DOI, else OpenAlex by DOI): 'empty' for
                                   records with a blank abstract, 'all' for every record with an
                                   identifier; only a result whose title is the stored paper's is
                                   adopted (see refetch_abstracts). Not with AI4SCI_OFFLINE=1
                                   (the four maintenance modes read the corpus once, apply repair,
                                   re-fetch, prune and re-file in that order, then rewrite the
                                   outputs offline; PRUNE_OFFTOPIC and REFILE_RXIV refuse a corpus
                                   marked abstract-free by a public export, see PUBLIC_MARKER)
           AI4SCI_ARXIV_PAGES=3    arXiv relevance pass reads up to N pages of 100 per query (default 1)
           AI4SCI_PUBMED_RETMAX=200  PubMed ids per request (default 50)
           AI4SCI_BIORXIV_DAYS=180   bioRxiv/medRxiv window in days (default 45)
           AI4SCI_ARXIV_SLEEP=8      seconds between arXiv requests (default 8: 5 s locked the
                                     address out for 78 minutes)
           AI4SCI_OPENALEX_SLEEP=0.6  AI4SCI_S2_SLEEP=1.5   seconds between OpenAlex / S2 requests

Outputs (in papers/ beside this file):
  - papers-0001.json ...   machine-readable corpus in shards of 10,000 papers (GitHub refuses
                           files over 100 MB); read them all, in shard-number order, as one list.
                           A record whose abstract came from a known fetch carries
                           'abstract_source' (arxiv, openalex, s2, pubmed, biorxiv, medrxiv);
                           bioRxiv/medRxiv records carry the API's 'license'. Unknown keys are
                           kept as they are.
  - papers.csv             flat spreadsheet view
  - categories.json        category id to title and scope ('why'); the web UI reads the titles
  - README.md             overview, counts per source and category, most-cited papers
  - categories/NN_*.md    one reading list per category, landmarks first, then by citations
A public copy of these outputs with every abstract blanked is written elsewhere by
tools/export_public_corpus.py (it reuses write_outputs with an output directory and abstracts=False).

Re-runnable and accumulating: each run starts from the stored corpus and dedups into it. Requests
are paced per source, a phase stops on refusal or repeated rate limits, and the deadline bounds
every request. To rewrite the outputs without any request: AI4SCI_OFFLINE=1 python3 collect_papers.py
"""

import concurrent.futures as cf
import csv
import difflib
import functools
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.parse
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# Harden XML parsing against XXE / billion-laughs (arXiv is trusted, but cheap
# defense-in-depth). Prefer defusedxml; fall back to stdlib if unavailable.
try:
    import defusedxml.ElementTree as ET  # type: ignore
    from xml.etree.ElementTree import ParseError  # noqa: F401
    ET.ParseError = ParseError  # defusedxml re-exports parsers, not the error
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent / "papers"
CAT_DIR = OUT / "categories"
# Contact address the APIs ask automated clients for (OpenAlex/Crossref "polite pool", NCBI).
# None is sent by default (generic client name, no contact parameter): slower shared rate-limit
# pools, but nothing personal leaves the host. To use the polite pools, the person running the
# collector sets AI4SCI_CONTACT=<their address> themselves; no address is stored in this file.
MAILTO = os.environ.get("AI4SCI_CONTACT", "").strip()
USER_AGENT = (f"ai4science-collector/1.0 (mailto:{MAILTO})" if MAILTO
              else "ai4science-collector/1.0")


def _contact(param: str = "mailto") -> str:
    """'&<param>=<address>' for a request URL, or '' when no contact address is configured."""
    return f"&{param}={urllib.parse.quote(MAILTO)}" if MAILTO else ""

def _env_raw(name: str) -> str:
    return os.environ.get(name, "").strip()


def _env_flag(name: str) -> bool:
    """A 0/1 switch: unset, '' or '0' is off, '1' is on. Anything else ('true', 'yes', a typo) stops
    the run, because quietly reading it as off would change what runs."""
    raw = _env_raw(name)
    if raw not in ("", "0", "1"):
        raise SystemExit(f"{name}={os.environ.get(name)!r}: use 1 to turn it on (or 0 / unset for off)")
    return raw == "1"


def _env_int(name: str, default: int, lo: int) -> int:
    """An integer >= lo; unset or '' gives the default, anything else that is not one stops the run."""
    raw = _env_raw(name)
    if raw == "":
        return default
    try:
        v = int(raw)
    except ValueError:
        v = None
    if v is None or v < lo:
        raise SystemExit(f"{name}={os.environ.get(name)!r}: expected a whole number >= {lo} "
                         f"(default {default})")
    return v


def _env_float(name: str, default: float, lo: float) -> float:
    """A finite number >= lo; unset or '' gives the default, anything else stops the run."""
    raw = _env_raw(name)
    if raw == "":
        return default
    try:
        v = float(raw)
    except ValueError:
        v = None
    if v is None or not math.isfinite(v) or v < lo:
        raise SystemExit(f"{name}={os.environ.get(name)!r}: expected a number >= {lo:g} "
                         f"(default {default:g})")
    return v


# Wall-clock guard: collection stops after this many seconds, then writes whatever it has.
# Checking the clock only between queries did not hold it: one query can spend minutes in request
# timeouts, retries, extra pages and second passes (measured with every request timing out and
# AI4SCI_DEADLINE=600: the run wrote at 666 s for arXiv and OpenAlex and at 697.5 s for Semantic
# Scholar). Now fetch() starts no request with 6 s or less left, caps each request's timeout at the
# time left minus FETCH_MARGIN and skips a backoff sleep that would cross it, and the phases' pauses
# stop at the deadline, so the collection phases end by the deadline and the outputs are written then
# (the abstract backfill and Crossref enrichment are bounded by the same clock).
# main() re-reads it through read_config() and restarts the clock after AI4SCI_PRESLEEP.
DEADLINE_SECONDS = _env_int("AI4SCI_DEADLINE", 540, 1)
START = time.monotonic()
FETCH_MARGIN = 5.0          # seconds kept free before the deadline when sizing a request's timeout


def time_left() -> float:
    return DEADLINE_SECONDS - (time.monotonic() - START)


def _pause(seconds: float):
    """time.sleep, cut short at the deadline (a pause never carries the run past it)."""
    time.sleep(max(0.0, min(seconds, time_left())))


# ---------------------------------------------------------------------------
# Taxonomy: category id -> {title, why (the category's scope, one sentence), queries[]}
# Each query runs on arXiv (relevance and newest-first passes), OpenAlex and Semantic Scholar, and
# on PubMed for the BIOMED_CATS prefixes only; bioRxiv/medRxiv are not queried: their recent window
# is matched to the biomedical categories by keywords (_match_categories).
# ---------------------------------------------------------------------------
CATEGORIES = {
    "01_autonomous-ai-scientists": {
        "title": "End-to-End Research Agents",
        "why": "Systems that run a research cycle end to end, from hypothesis through experiment to a reported finding.",
        "queries": [
            "autonomous AI scientist research automation",
            "automated scientific discovery agent",
            "LLM agent automated research end to end",
            "self-driving discovery closed loop autonomous",
        ],
    },
    "02_hypothesis-generation": {
        "title": "Hypothesis Generation",
        "why": "Methods that propose hypotheses or research ideas: language-model ideation, literature-based discovery, knowledge-graph link prediction.",
        "queries": [
            "automated hypothesis generation language model",
            "literature based discovery hypothesis",
            "knowledge graph scientific hypothesis generation",
            "LLM research idea generation novelty",
            "scientific hypothesis generation language model agent",
            "research ideation brainstorming large language model",
            "causal hypothesis discovery machine learning",
            "automated conjecture generation mathematics",
            "drug repurposing hypothesis generation machine learning",
            "knowledge graph link prediction scientific discovery",
            "analogical reasoning scientific hypothesis generation",
            "hypothesis ranking evaluation language model",
        ],
    },
    "03_experiment-design-automation": {
        "title": "Experiment Design & Automation (self-driving labs)",
        "why": "Turning a hypothesis into an experiment: self-driving laboratories, active learning, Bayesian optimization, closed-loop control.",
        "queries": [
            "self-driving laboratory autonomous experimentation",
            "closed-loop optimization experimental design",
            "Bayesian optimization experimental design science",
            "active learning experiment design materials",
            "robotic chemistry autonomous synthesis",
        ],
    },
    "04_simulation-testing-environments": {
        "title": "Simulation & Testing Environments (in-silico)",
        "why": "In-silico test environments: surrogate and differentiable simulation, neural operators, world models, machine-learned interatomic potentials.",
        "queries": [
            "machine learning surrogate model simulation",
            "differentiable physics simulation learning",
            "machine learning interatomic potential molecular dynamics",
            "neural operator partial differential equations",
            "world model simulation scientific environment",
        ],
    },
    "05_scientific-discovery-ml": {
        "title": "Scientific Discovery with ML (laws, equations, causality)",
        "why": "Extracting laws and relations from data: symbolic regression, governing-equation discovery, causal discovery.",
        "queries": [
            "symbolic regression scientific discovery",
            "discovering governing equations data",
            "machine learning discover physical laws",
            "causal discovery observational data",
        ],
    },
    "06_foundation-models-for-science": {
        "title": "Foundation Models for Science",
        "why": "Pretrained models for scientific data: domain foundation models and scientific, protein and molecule language models.",
        "queries": [
            "foundation model scientific data",
            "protein language model representation",
            "large language model chemistry molecules",
            "multimodal foundation model science",
        ],
    },
    "07_llm-reasoning-agents": {
        "title": "LLM Reasoning, Tools & Multi-Agent Frameworks",
        "why": "Language-model reasoning, tool use, planning and multi-agent collaboration, as applied to research tasks.",
        "queries": [
            "large language model scientific reasoning tool use",
            "multi-agent large language model research assistant",
            "LLM planning tool augmented reasoning",
            "language model code generation data analysis agent",
            "chain of thought reasoning large language model",
            "ReAct reasoning acting language model agents",
            "tool learning function calling large language model",
            "language model agent memory long horizon planning",
            "self reflection self correction language model agent",
            "retrieval augmented reasoning language model",
            "multi-agent debate collaboration language model",
            "autonomous research agent scientific workflow",
        ],
    },
    "08_domain-applications": {
        "title": "Domain Applications (bio, chem, materials, physics, math, climate)",
        "why": "Machine-learning applications in biology, chemistry, materials, physics, mathematics and climate.",
        "queries": [
            "deep learning protein structure prediction",
            "machine learning materials discovery generative",
            "deep learning drug discovery molecule generation",
            "machine learning weather climate forecasting",
            "AI mathematics theorem proving discovery",
            "graph neural network quantum chemistry",
        ],
    },
    "09_evaluation-benchmarks": {
        "title": "Evaluation & Benchmarks",
        "why": "Benchmarks, reproducibility studies and evaluations of AI-driven scientific work.",
        "queries": [
            "benchmark scientific reasoning language model",
            "evaluation automated scientific discovery agent",
            "reproducibility machine learning science",
            "benchmark research agents tasks",
        ],
    },
    "10_data-knowledge-infra": {
        "title": "Data & Knowledge Infrastructure (RAG, extraction, KGs)",
        "why": "Literature and data infrastructure: retrieval-augmented generation, information extraction, knowledge graphs, claim verification.",
        "queries": [
            "retrieval augmented generation scientific literature",
            "scientific information extraction language model",
            "scientific knowledge graph construction",
            "literature mining text mining discovery",
            "dense passage retrieval scientific documents",
            "vector database embedding semantic search",
            "document parsing PDF scientific table extraction",
            "named entity recognition relation extraction biomedical",
            "ontology construction scientific domain knowledge",
            "hybrid retrieval reranking question answering",
            "scientific claim verification evidence retrieval",
            "data integration heterogeneous scientific databases",
        ],
    },
    "11_overview-position": {
        "title": "Overviews, Surveys & Position Papers (AI for Science)",
        "why": "Surveys, reviews, perspectives and position papers on AI for science.",
        "queries": [
            "survey artificial intelligence scientific discovery",
            "review machine learning science applications",
            "large language models science survey agents",
            "autonomous agents scientific discovery survey",
            "foundation models science survey review",
            "AI for science perspective opportunities challenges",
            "machine learning physical sciences review",
            "large language models scientific research perspective",
            "automated scientific discovery vision position paper",
            "trustworthy reliable AI scientific discovery",
            "generative AI drug discovery review",
            "scientific machine learning survey methods",
        ],
    },
    "12_biology-genomics": {
        "title": "Biology, Genomics & Drug Discovery",
        "why": "Omics, protein and RNA modeling, cell imaging, antibody design and drug discovery.",
        "queries": [
            "single cell genomics deep learning",
            "protein design generative deep learning",
            "drug discovery molecular generation deep learning",
            "deep learning genomics gene expression prediction",
            "RNA structure prediction deep learning",
            "machine learning antibody design",
            "deep learning microscopy cell imaging",
            "foundation model single cell biology",
        ],
    },
    "13_chemistry-materials": {
        "title": "Chemistry, Catalysis & Materials",
        "why": "Catalysis, molecular and crystal design, reaction prediction, retrosynthesis and materials screening.",
        "queries": [
            "machine learning catalysis catalyst discovery",
            "generative model molecular design chemistry",
            "machine learning battery materials discovery",
            "retrosynthesis reaction prediction deep learning",
            "crystal structure prediction machine learning",
            "machine learning interatomic potential materials",
            "high throughput materials screening machine learning",
            "machine learning chemical reaction yield prediction",
            "graph neural network molecular property prediction",
            "machine learning metal organic framework MOF",
            "machine learning polymer informatics design",
            "machine learning high entropy alloy discovery",
            "deep learning density functional theory surrogate",
            "diffusion model materials generation inverse design",
            "machine learning electrocatalyst oxygen evolution reduction",
            "machine learning solid state electrolyte battery",
            "machine learning perovskite solar cell materials",
            "self driving laboratory autonomous chemistry synthesis",
            "machine learning band gap prediction semiconductor",
            "active learning Bayesian optimization materials discovery",
        ],
    },
    "14_physics-astronomy": {
        "title": "Physics, Astronomy & Cosmology",
        "why": "Particle physics, cosmology, gravitational waves, plasma and fusion control, turbulence and astronomical surveys.",
        "queries": [
            "machine learning particle physics collider",
            "deep learning cosmology large scale structure",
            "machine learning gravitational wave detection",
            "deep learning plasma fusion tokamak control",
            "machine learning computational fluid dynamics turbulence",
            "physics informed neural network simulation",
            "machine learning quantum many body physics",
            "deep learning astronomical survey classification",
        ],
    },
    "15_earth-climate": {
        "title": "Earth System, Climate & Weather",
        "why": "Weather forecasting, climate-model emulation and downscaling, and Earth-observation foundation models.",
        "queries": [
            "deep learning weather forecasting global",
            "machine learning climate model emulation",
            "foundation model earth observation remote sensing",
            "deep learning precipitation nowcasting",
            "machine learning climate downscaling",
            "neural network earth system model surrogate",
        ],
    },
    "16_health-neuroscience": {
        "title": "Medicine, Health & Neuroscience",
        "why": "Medical imaging, electronic health records, pathology, neuroscience and disease forecasting.",
        "queries": [
            "deep learning medical imaging diagnosis",
            "machine learning electronic health records prediction",
            "deep learning neuroscience brain connectivity",
            "machine learning epidemiology disease forecasting",
            "foundation model medical imaging pathology",
            "machine learning clinical trial optimization",
        ],
    },
    "17_math-cs-theory": {
        "title": "Mathematics, Algorithms & Software",
        "why": "Automated theorem proving, mathematical reasoning, algorithm discovery and program synthesis.",
        "queries": [
            "automated theorem proving machine learning",
            "neural network algorithm discovery optimization",
            "large language model mathematical reasoning proof",
            "program synthesis scientific computing",
            "machine learning combinatorial optimization discovery",
            "reinforcement learning algorithm discovery",
        ],
    },
    "18_ml-methods-for-science": {
        "title": "Machine-Learning Methods Used Across Fields",
        "why": "Methods used across scientific fields: diffusion models, equivariant networks, neural operators, simulation-based inference, causal inference, uncertainty quantification.",
        "queries": [
            "diffusion model scientific generation design",
            "equivariant geometric deep learning molecules",
            "neural operator learning partial differential equations",
            "simulation based inference likelihood free",
            "active learning experimental design science",
            "causal discovery causal inference machine learning",
            "uncertainty quantification deep learning conformal",
            "graph neural network scientific data",
            "generative flow networks GFlowNet discovery",
            "neurosymbolic reasoning scientific discovery",
            "reinforcement learning scientific experiment control",
            "self supervised learning scientific representation",
        ],
    },
    "19_quantum-computing-physics": {
        "title": "Quantum Computing & Quantum Physics",
        "why": "Machine learning for quantum computing and quantum physics: error-correction decoding, quantum control, variational circuits, state tomography, many-body and electronic-structure problems.",
        "queries": [
            "machine learning quantum computing algorithms",
            "deep learning quantum error correction decoding",
            "reinforcement learning quantum control optimization",
            "neural network quantum state tomography",
            "machine learning quantum many body physics",
            "variational quantum circuits machine learning",
            "neural network quantum chemistry electronic structure",
            "machine learning quantum simulation condensed matter",
            "deep learning quantum entanglement detection",
            "transformer quantum computing optimization",
            # PQC = parameterized quantum circuits (quantum ML)
            "parameterized quantum circuits variational quantum algorithms",
            "quantum neural network barren plateau training",
            "quantum machine learning kernel methods",
            # PQC = post-quantum cryptography
            "post quantum cryptography machine learning",
            "deep learning side channel attack post quantum cryptography",
            "machine learning lattice based cryptography",
            # quantum error correction / mitigation
            "machine learning quantum error mitigation",
            "neural network surface code decoder quantum",
            "deep learning fault tolerant quantum computing",
            # quantum (loop/radiative) corrections in physics
            "machine learning quantum corrections lattice field theory",
        ],
    },
    "20_energy-batteries-sustainability": {
        "title": "Energy, Batteries, Catalysis & Sustainability",
        "why": "Battery electrolytes and cathodes, electrocatalysts, carbon-capture frameworks, photovoltaics and grid storage.",
        "queries": [
            "machine learning battery electrolyte discovery",
            "deep learning cathode material design lithium",
            "machine learning electrocatalyst discovery",
            "generative model metal organic framework carbon capture",
            "machine learning solar cell perovskite discovery",
            "machine learning interatomic potential battery materials",
            "active learning catalyst screening density functional theory",
            "machine learning grid energy storage optimization",
        ],
    },
    "21_cryptography-security-ml": {
        "title": "Cryptography, Security & ML (incl. post-quantum)",
        "why": "Machine learning for the security of software and of AI systems themselves: vulnerability and malware detection, LLM agents in offensive and defensive security, prompt injection and poisoning, privacy attacks, and privacy-preserving computation. Cryptography proper -- the schemes, their parameters, their cryptanalysis and the migration to post-quantum ones -- is category 35.",
        "queries": [
            "machine learning attack learning with errors lattice",
            "transformer cryptanalysis lattice reduction",
            "neural network side channel attack post quantum",
            "machine learning differential cryptanalysis block cipher",
            "deep learning vulnerability detection source code",
            "large language model cybersecurity agent penetration testing",
            "machine learning malware detection adversarial",
            "formal verification neural network cryptographic protocol",
            "prompt injection defense large language model agent",
            "data poisoning backdoor attack machine learning model",
            "membership inference privacy attack machine learning",
            "secure multiparty computation private machine learning inference",
        ],
    },
    "22_immunology-infectious-disease": {
        "title": "Immunology, Infectious Disease & Vaccines",
        "why": "Antibody, epitope and vaccine design, antimicrobial discovery, immune-repertoire models and viral-escape prediction.",
        "queries": [
            "deep learning antibody design affinity maturation",
            "machine learning epitope prediction vaccine design",
            "antimicrobial peptide discovery deep learning",
            "machine learning antibiotic discovery generative",
            "T cell receptor specificity prediction deep learning",
            "machine learning viral evolution escape prediction",
            "language model immune repertoire",
            "deep learning host pathogen interaction prediction",
        ],
    },
    "23_robotics-embodied-automation": {
        "title": "Robotics, Embodied AI & Lab Automation",
        "why": "Robot learning for laboratory automation, manipulation policies, language-model task planning and sim-to-real transfer.",
        "queries": [
            "robot learning laboratory automation chemistry",
            "vision language action model robot manipulation",
            "large language model robot task planning",
            "reinforcement learning sim to real transfer robotics",
            "foundation model embodied agent",
            "mobile robot autonomous laboratory experiments",
            "imitation learning diffusion policy manipulation",
            "digital twin robotic process optimization",
        ],
    },
    "24_protein-design-structural-biology": {
        "title": "Protein Design, Structure & Molecular Machines",
        "why": "Protein structure prediction and design, inverse folding, enzyme design, cryo-EM analysis and conformational ensembles.",
        "queries": [
            "diffusion model de novo protein design",
            "protein language model fitness prediction",
            "protein protein interaction structure prediction deep learning",
            "enzyme design machine learning directed evolution",
            "biomolecular complex structure prediction ligand",
            "inverse folding sequence design neural network",
            "cryo-EM deep learning structure determination",
            "protein dynamics conformational ensemble generative model",
        ],
    },
    "25_epidemiology-public-health": {
        "title": "Epidemiology, Clinical Trials & Public Health",
        "why": "Epidemic forecasting, causal inference on observational health data, clinical-trial design, pharmacovigilance and evidence synthesis.",
        "queries": [
            "machine learning epidemic forecasting",
            "causal inference observational health data machine learning",
            "large language model clinical trial design",
            "deep learning electronic health records prediction",
            "machine learning drug safety pharmacovigilance",
            "foundation model population health",
            "agent based model epidemiology calibration machine learning",
            "LLM systematic review evidence synthesis automation",
        ],
    },
    "26_agriculture-ecology-environment": {
        "title": "Agriculture, Ecology & Environmental Science",
        "why": "Crop yield, plant phenotyping, species distribution, environmental DNA, soil carbon, wildfire and water-quality monitoring.",
        "queries": [
            "machine learning crop yield prediction remote sensing",
            "deep learning plant phenotyping genomics",
            "machine learning biodiversity species distribution",
            "deep learning environmental DNA metagenomics",
            "machine learning soil carbon modeling",
            "foundation model earth observation agriculture",
            "machine learning wildfire prediction ecology",
            "deep learning water quality pollution monitoring",
        ],
    },
    # ---- added 2026-11: fields the corpus did not cover at all ----
    "27_pharmacology-admet-drug-development": {
        "title": "Pharmacology, ADMET & Translational Drug Development",
        "why": "ADMET and pharmacokinetic prediction, toxicity, virtual screening, binding free energy, target identification and systems pharmacology.",
        "queries": [
            "machine learning ADMET property prediction benchmark",
            "deep learning pharmacokinetics prediction clearance bioavailability",
            "physiologically based pharmacokinetic modeling machine learning",
            "machine learning drug toxicity prediction hepatotoxicity cardiotoxicity",
            "deep learning docking ultra-large library virtual screening",
            "active learning binding free energy lead optimization",
            "machine learning target identification human genetics prioritization",
            "quantitative systems pharmacology machine learning model",
            "drug combination synergy prediction deep learning",
            "machine learning PROTAC targeted protein degradation design",
            "DNA-encoded library machine learning hit discovery",
            "machine learning pharmaceutical formulation solubility prediction",
        ],
    },
    "28_social-science-economics-behavior": {
        "title": "Computational Social Science, Economics & Human Behavior",
        "why": "Language models as simulated survey respondents and economic agents, agent-based social simulation, causal machine learning in economics, and behavior prediction.",
        "queries": [
            "large language model simulation human survey respondents",
            "LLM agents economic experiments homo silicus",
            "LLM generative agent-based social simulation",
            "double machine learning causal inference economics",
            "LLM computational social science text annotation",
            "foundation model human cognition behavior prediction",
            "machine learning macroeconomic forecasting nowcasting",
            "deep reinforcement learning economic policy design",
            "large language model opinion dynamics polarization simulation",
            "science of science machine learning citation innovation",
            "satellite imagery machine learning poverty mapping",
            "LLM automated social science hypothesis testing experiments",
        ],
    },
    "29_scientific-computing-hpc-software": {
        "title": "Scientific Computing, HPC & Research Software",
        "why": "Scientific code generation and translation, learned solvers and preconditioners, mesh generation, differentiable programming and performance autotuning.",
        "queries": [
            "large language model scientific code generation benchmark",
            "LLM parallel code generation MPI OpenMP HPC",
            "legacy Fortran translation C++ large language model",
            "learned preconditioner neural network sparse linear solver",
            "machine learning accelerated multigrid iterative solver",
            "neural network mesh generation adaptive mesh refinement",
            "differentiable programming automatic differentiation scientific computing",
            "machine learning compiler autotuning performance optimization",
            "AI agent scientific workflow orchestration supercomputer",
            "neural lossy compression scientific simulation data",
            "large language model agent simulation setup automation",
            "machine learning mixed precision numerical linear algebra",
        ],
    },
    "30_research-integrity-governance": {
        "title": "Research Integrity, Governance & Safety of AI-Driven Science",
        "why": "Documented failure modes of AI-generated science (fabricated citations, data leakage, post-hoc selection, unreliable automated review, dual-use risk) and governance of AI in research.",
        "queries": [
            "large language model peer review automation evaluation",
            "AI-generated scientific paper detection paper mills",
            "LLM fabricated citations hallucinated references scholarly writing",
            "evaluation pitfalls AI scientist systems data leakage",
            "replication prediction machine learning scientific claims",
            "dual-use biosecurity risk AI biological design tools",
            "AI governance regulation foundation models policy",
            "p-hacking multiple testing automated discovery false discovery",
            "image manipulation detection scientific publications deep learning",
            "large language model usage scientific writing prevalence",
            "human oversight autonomous laboratory safety alignment",
            "authorship accountability generative AI research ethics",
        ],
    },
    "31_engineering-design-eda": {
        "title": "Engineering Design (Aerospace, Mechanical, Chip/EDA)",
        "why": "Hardware-description code generation, chip placement, analog circuit sizing, design-space exploration, CAD generation and topology optimization.",
        "queries": [
            "large language model Verilog RTL code generation",
            "reinforcement learning chip placement floorplanning",
            "machine learning analog circuit sizing optimization",
            "LLM agent electronic design automation flow",
            "machine learning high-level synthesis design space exploration",
            "text-to-CAD generation large language model",
            "deep generative model engineering design synthesis",
            "neural network topology optimization structural design",
            "aerodynamic shape optimization deep learning surrogate",
            "machine learning aircraft multidisciplinary design optimization",
            "graph neural network finite element structural surrogate",
            "deep learning automotive aerodynamics drag prediction dataset",
        ],
    },
    "32_synthetic-biology-metabolic-engineering": {
        "title": "Synthetic Biology & Metabolic Engineering",
        "why": "Design-build-test-learn cycles in biofoundries: strain and pathway design, genetic circuits, promoters, metabolic models and enzyme kinetics.",
        "queries": [
            "machine learning metabolic engineering strain optimization",
            "design-build-test-learn cycle biofoundry automation machine learning",
            "deep learning genetic circuit design synthetic biology",
            "machine learning synthetic promoter design gene expression",
            "genome-scale metabolic model machine learning flux prediction",
            "biosynthetic pathway design retrobiosynthesis deep learning",
            "deep learning enzyme turnover number kinetics prediction",
            "codon optimization deep learning protein expression",
            "cell-free protein synthesis machine learning optimization",
            "machine learning fermentation bioprocess optimization",
            "deep learning biosynthetic gene cluster natural products",
            "LLM agent synthetic biology automated design",
        ],
    },
    "33_geoscience-subsurface-solid-earth": {
        "title": "Geoscience, Subsurface & Solid Earth",
        "why": "Earthquake detection, seismic imaging and inversion, mineral prospecting, subsurface flow and CO2 storage, geothermal and volcanic monitoring.",
        "queries": [
            "deep learning earthquake detection phase picking",
            "seismic foundation model interpretation self-supervised",
            "deep learning full waveform inversion seismic imaging",
            "machine learning mineral prospectivity mapping exploration",
            "neural operator subsurface flow CO2 storage reservoir",
            "machine learning geothermal reservoir characterization",
            "deep learning well log lithology prediction",
            "machine learning volcano eruption forecasting monitoring",
            "machine learning landslide susceptibility InSAR deformation",
            "machine learning earthquake forecasting aftershock",
            "geoscience large language model domain adaptation",
            "machine learning geochemistry rock mineral classification",
        ],
    },
    "34_scientific-instrumentation-facilities": {
        "title": "Scientific Instrumentation & Experimental Facilities",
        "why": "Machine learning for control of accelerators, beamlines, microscopes and telescopes, and for steering experiments at shared facilities.",
        "queries": [
            "machine learning particle accelerator tuning Bayesian optimization",
            "reinforcement learning accelerator beam control",
            "autonomous synchrotron beamline alignment experiment steering",
            "autonomous X-ray neutron scattering experiment active learning",
            "LLM agent autonomous microscopy experiment control",
            "deep learning electron microscopy atomic resolution analysis",
            "autonomous scanning probe microscopy machine learning",
            "machine learning adaptive optics wavefront control telescope",
            "machine learning telescope scheduling survey operations",
            "real-time machine learning FPGA detector trigger",
            "deep learning denoising low-dose scientific imaging",
            "digital twin scientific user facility machine learning",
        ],
    },
    "35_post-quantum-cryptography": {
        "title": "Post-Quantum Cryptography, Cryptanalysis & Migration",
        "why": "The mathematics behind modern encryption and what threatens it: lattice, code, "
               "isogeny and hash-based schemes and their standardised parameter sets; classical, "
               "quantum and machine-learning attack cost estimates; lattice reduction; "
               "side-channel and fault resistance; and the defensive side — hybrid key exchange, "
               "crypto agility and migration planning. Category 21 holds the separate literature "
               "on machine learning for software and AI-system security. The platform's "
               "`cryptography` domain (`aiscience boundary`, "
               "phase0/aiscience/discovery/lwe.py) screens attack configurations on this problem "
               "class, and phase0/aiscience/discovery/margin.py reports how far a measured "
               "frontier sits from a standardised parameter set.",
        "queries": [
            # the schemes and their parameters
            "post-quantum cryptography lattice-based key encapsulation parameter selection",
            "module learning with errors Kyber ML-KEM security analysis",
            "lattice-based signature Dilithium ML-DSA security analysis",
            "hash-based signature SPHINCS stateless scheme analysis",
            "code-based cryptography McEliece decoding attack",
            "isogeny-based cryptography attack SIDH",
            "NTRU lattice cryptosystem security estimate",
            "fully homomorphic encryption parameter security sparse secret",
            # attack cost: classical, quantum, machine-learning
            "concrete hardness learning with errors lattice estimator attack cost",
            "lattice reduction BKZ block size estimate security level",
            "primal dual hybrid attack learning with errors sparse secret",
            "quantum resource estimate Shor algorithm factoring elliptic curve",
            "Grover search quantum attack symmetric cipher cost",
            "machine learning attack learning with errors secret recovery transformer",
            "neural network cryptanalysis block cipher differential distinguisher",
            "deep learning side channel attack lattice cryptography key recovery",
            "fault injection attack post-quantum signature implementation",
            "large language model cryptanalysis automated attack discovery",
            # the defensive side: mitigation, agility, migration
            "masking countermeasure lattice cryptography implementation side channel",
            "constant-time implementation post-quantum cryptography verification",
            "formal verification post-quantum cryptographic implementation proof",
            "hybrid key exchange post-quantum classical TLS deployment",
            "cryptographic agility migration post-quantum inventory planning",
            "harvest now decrypt later quantum threat timeline risk",
            "post-quantum cryptography migration enterprise protocol transition",
            "security margin parameter choice conservative post-quantum standard",
        ],
    },
}


# Categories whose primary literature lives in PubMed / bioRxiv / medRxiv (arXiv under-covers them).
BIOMED_CATS = ("12_", "16_", "22_", "24_", "25_", "26_", "27_", "32_")
BIORXIV_SUBJECTS = {
    "bioinformatics", "biochemistry", "biophysics", "molecular biology", "genomics", "genetics",
    "immunology", "microbiology", "neuroscience", "synthetic biology", "systems biology",
    "cancer biology", "pharmacology and toxicology", "evolutionary biology", "ecology", "plant biology",
    "cell biology", "developmental biology", "physiology", "pathology",
}
MEDRXIV_SUBJECTS = {
    "epidemiology", "infectious diseases (except hiv/aids)", "public and global health",
    "health informatics", "oncology", "genetic and genomic medicine", "cardiovascular medicine",
    "neurology", "psychiatry and clinical psychology", "pharmacology and therapeutics",
}


# ---------------------------------------------------------------------------
# Curated landmark papers: widely cited AI-for-science work, hand-seeded so the
# corpus contains these papers regardless of search noise
# or API rate limits. Identifiers (arXiv id / DOI) are included for verification and
# decide identity in merge(). Citation counts are left null here rather than fabricated;
# merge() gives a landmark the largest count of any record merged into it (OpenAlex,
# Semantic Scholar, or Crossref enrichment), and only the curated venue overrides what
# the stored record holds. Each entry: (title, authors, year, venue, arxiv, doi, category).
# ---------------------------------------------------------------------------
LANDMARKS = [
    # --- 01 Autonomous AI scientists ---
    ("The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery",
     ["Chris Lu", "Cong Lu", "Robert Tjarko Lange", "Jakob Foerster", "Jeff Clune", "David Ha"],
     2024, "arXiv", "2408.06292", "", "01_autonomous-ai-scientists"),
    ("Towards an AI co-scientist",
     ["Juraj Gottweis", "Wei-Hung Weng", "Alexander Daryin", "et al. (Google)"],
     2025, "arXiv", "2502.18864", "", "01_autonomous-ai-scientists"),
    ("Autonomous chemical research with large language models",
     ["Daniil A. Boiko", "Robert MacKnight", "Ben Kline", "Gabe Gomes"],
     2023, "Nature", "", "10.1038/s41586-023-06792-0", "01_autonomous-ai-scientists"),
    ("Augmenting large language models with chemistry tools (ChemCrow)",
     ["Andres M. Bran", "Sam Cox", "Oliver Schilter", "Carlo Baldassari", "Andrew D. White", "Philippe Schwaller"],
     2024, "Nature Machine Intelligence", "2304.05376", "10.1038/s42256-024-00832-8", "01_autonomous-ai-scientists"),
    ("A mobile robotic chemist",
     ["Benjamin Burger", "Phillip M. Maffettone", "Vladimir V. Gusev", "et al."],
     2020, "Nature", "", "10.1038/s41586-020-2442-2", "01_autonomous-ai-scientists"),
    ("Empowering biomedical discovery with AI agents",
     ["Shanghua Gao", "Ada Fang", "Yepeng Huang", "et al.", "Marinka Zitnik"],
     2024, "Cell", "2404.02831", "10.1016/j.cell.2024.09.022", "01_autonomous-ai-scientists"),
    # --- 02 Hypothesis generation ---
    ("Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers",
     ["Chenglei Si", "Diyi Yang", "Tatsunori Hashimoto"],
     2024, "arXiv", "2409.04109", "", "02_hypothesis-generation"),
    ("Large Language Models for Automated Open-domain Scientific Hypotheses Discovery",
     ["Zonglin Yang", "Xinya Du", "Junxian Li", "et al."],
     2023, "arXiv (ACL Findings)", "2309.02726", "", "02_hypothesis-generation"),
    ("SciMON: Scientific Inspiration Machines Optimized for Novelty",
     ["Qingyun Wang", "Doug Downey", "Heng Ji", "Tom Hope"],
     2023, "arXiv (ACL)", "2305.14259", "", "02_hypothesis-generation"),
    ("On scientific understanding with artificial intelligence",
     ["Mario Krenn", "Robert Pollice", "Si Yue Guo", "et al."],
     2022, "Nature Reviews Physics", "2204.01467", "10.1038/s42254-022-00518-3", "02_hypothesis-generation"),
    # --- 03 Experiment design & automation ---
    ("Closed-loop optimization of fast-charging protocols for batteries with machine learning",
     ["Peter M. Attia", "Aditya Grover", "Norman Jin", "et al."],
     2020, "Nature", "", "10.1038/s41586-020-1994-5", "03_experiment-design-automation"),
    ("The rise of self-driving labs in chemical and materials sciences",
     ["Milad Abolhasani", "Eugenia Kumacheva"],
     2023, "Nature Synthesis", "", "10.1038/s44160-022-00231-0", "03_experiment-design-automation"),
    ("Autonomous experimentation systems for materials development",
     ["Eric Stach", "Brian DeCost", "A. Gilad Kusne", "et al."],
     2021, "Matter", "", "10.1016/j.matt.2021.06.036", "03_experiment-design-automation"),
    # --- 04 Simulation & testing environments ---
    ("Physics-informed neural networks: A deep learning framework for solving forward and inverse problems",
     ["Maziar Raissi", "Paris Perdikaris", "George Em Karniadakis"],
     2019, "Journal of Computational Physics", "", "10.1016/j.jcp.2018.10.045", "04_simulation-testing-environments"),
    ("Fourier Neural Operator for Parametric Partial Differential Equations",
     ["Zongyi Li", "Nikola Kovachki", "Kamyar Azizzadenesheli", "et al.", "Anima Anandkumar"],
     2020, "arXiv (ICLR 2021)", "2010.08895", "", "04_simulation-testing-environments"),
    ("Learning to Simulate Complex Physics with Graph Networks",
     ["Alvaro Sanchez-Gonzalez", "Jonathan Godwin", "Tobias Pfaff", "et al."],
     2020, "arXiv (ICML)", "2002.09405", "", "04_simulation-testing-environments"),
    ("MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields",
     ["Ilyes Batatia", "Dávid P. Kovács", "Gregor N. C. Simm", "et al."],
     2022, "arXiv (NeurIPS)", "2206.07697", "", "04_simulation-testing-environments"),
    # --- 05 Scientific discovery with ML ---
    ("Discovering governing equations from data by sparse identification of nonlinear dynamical systems (SINDy)",
     ["Steven L. Brunton", "Joshua L. Proctor", "J. Nathan Kutz"],
     2016, "PNAS", "", "10.1073/pnas.1517384113", "05_scientific-discovery-ml"),
    ("AI Feynman: A physics-inspired method for symbolic regression",
     ["Silviu-Marian Udrescu", "Max Tegmark"],
     2020, "Science Advances", "1905.11481", "10.1126/sciadv.aay2631", "05_scientific-discovery-ml"),
    ("Distilling Free-Form Natural Laws from Experimental Data",
     ["Michael Schmidt", "Hod Lipson"],
     2009, "Science", "", "10.1126/science.1165893", "05_scientific-discovery-ml"),
    ("Discovering Symbolic Models from Deep Learning with Inductive Biases",
     ["Miles Cranmer", "Alvaro Sanchez-Gonzalez", "Peter Battaglia", "et al."],
     2020, "arXiv (NeurIPS)", "2006.11287", "", "05_scientific-discovery-ml"),
    ("Mathematical discoveries from program search with large language models (FunSearch)",
     ["Bernardino Romera-Paredes", "Mohammadamin Barekatain", "Alexander Novikov", "et al."],
     2024, "Nature", "", "10.1038/s41586-023-06924-6", "05_scientific-discovery-ml"),
    ("Advancing mathematics by guiding human intuition with AI",
     ["Alex Davies", "Petar Veličković", "Lars Buesing", "et al."],
     2021, "Nature", "", "10.1038/s41586-021-04086-x", "05_scientific-discovery-ml"),
    # --- 06 Foundation models for science ---
    ("Highly accurate protein structure prediction with AlphaFold",
     ["John Jumper", "Richard Evans", "Alexander Pritzel", "et al."],
     2021, "Nature", "", "10.1038/s41586-021-03819-2", "06_foundation-models-for-science"),
    ("Accurate structure prediction of biomolecular interactions with AlphaFold3",
     ["Josh Abramson", "Jonas Adler", "Jack Dunger", "et al."],
     2024, "Nature", "", "10.1038/s41586-024-07487-w", "06_foundation-models-for-science"),
    ("Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2/ESMFold)",
     ["Zeming Lin", "Halil Akin", "Roshan Rao", "et al.", "Alexander Rives"],
     2023, "Science", "", "10.1126/science.ade2574", "06_foundation-models-for-science"),
    ("Galactica: A Large Language Model for Science",
     ["Ross Taylor", "Marcin Kardas", "Guillem Cucurull", "et al."],
     2022, "arXiv", "2211.09085", "", "06_foundation-models-for-science"),
    ("MatterGen: a generative model for inorganic materials design",
     ["Claudio Zeni", "Robert Pinsler", "Daniel Zügner", "et al."],
     2023, "arXiv (Nature 2025)", "2312.03687", "", "06_foundation-models-for-science"),
    # --- 07 LLM reasoning, tools & agents ---
    ("ReAct: Synergizing Reasoning and Acting in Language Models",
     ["Shunyu Yao", "Jeffrey Zhao", "Dian Yu", "et al."],
     2022, "arXiv (ICLR 2023)", "2210.03629", "", "07_llm-reasoning-agents"),
    ("Toolformer: Language Models Can Teach Themselves to Use Tools",
     ["Timo Schick", "Jane Dwivedi-Yu", "Roberto Dessì", "et al."],
     2023, "arXiv (NeurIPS)", "2302.04761", "", "07_llm-reasoning-agents"),
    ("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
     ["Jason Wei", "Xuezhi Wang", "Dale Schuurmans", "et al."],
     2022, "arXiv (NeurIPS)", "2201.11903", "", "07_llm-reasoning-agents"),
    ("Reflexion: Language Agents with Verbal Reinforcement Learning",
     ["Noah Shinn", "Federico Cassano", "Edward Berman", "et al."],
     2023, "arXiv (NeurIPS)", "2303.11366", "", "07_llm-reasoning-agents"),
    ("Voyager: An Open-Ended Embodied Agent with Large Language Models",
     ["Guanzhi Wang", "Yuqi Xie", "Yunfan Jiang", "et al."],
     2023, "arXiv", "2305.16291", "", "07_llm-reasoning-agents"),
    # --- 08 Domain applications ---
    ("Scaling deep learning for materials discovery (GNoME)",
     ["Amil Merchant", "Simon Batzner", "Samuel S. Schoenholz", "et al."],
     2023, "Nature", "", "10.1038/s41586-023-06735-9", "08_domain-applications"),
    ("Learning skillful medium-range global weather forecasting (GraphCast)",
     ["Remi Lam", "Alvaro Sanchez-Gonzalez", "Matthew Willson", "et al."],
     2023, "Science", "2212.12794", "10.1126/science.adi2336", "08_domain-applications"),
    ("Accurate medium-range global weather forecasting with 3D neural networks (Pangu-Weather)",
     ["Kaifeng Bi", "Lingxi Xie", "Hengheng Zhang", "et al."],
     2023, "Nature", "", "10.1038/s41586-023-06185-3", "08_domain-applications"),
    ("Solving olympiad geometry without human demonstrations (AlphaGeometry)",
     ["Trieu H. Trinh", "Yuhuai Wu", "Quoc V. Le", "He He", "Thang Luong"],
     2024, "Nature", "", "10.1038/s41586-023-06747-5", "08_domain-applications"),
    ("Magnetic control of tokamak plasmas through deep reinforcement learning",
     ["Jonas Degrave", "Federico Felici", "Jonas Buchli", "et al."],
     2022, "Nature", "", "10.1038/s41586-021-04301-9", "08_domain-applications"),
    ("De novo design of protein structure and function with RFdiffusion",
     ["Joseph L. Watson", "David Juergens", "Nathaniel R. Bennett", "et al."],
     2023, "Nature", "", "10.1038/s41586-023-06415-8", "08_domain-applications"),
    ("A graph placement methodology for fast chip design",
     ["Azalia Mirhoseini", "Anna Goldie", "Mustafa Yazgan", "et al."],
     2021, "Nature", "", "10.1038/s41586-021-03544-w", "08_domain-applications"),
    # --- 09 Evaluation & benchmarks ---
    ("GPQA: A Graduate-Level Google-Proof Q&A Benchmark",
     ["David Rein", "Betty Li Hou", "Asa Cooper Stickland", "et al."],
     2023, "arXiv", "2311.12022", "", "09_evaluation-benchmarks"),
    ("SciBench: Evaluating College-Level Scientific Problem-Solving Abilities of LLMs",
     ["Xiaoxuan Wang", "Ziniu Hu", "Pan Lu", "et al."],
     2023, "arXiv (ICML 2024)", "2307.10635", "", "09_evaluation-benchmarks"),
    ("MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation",
     ["Qian Huang", "Jian Vora", "Percy Liang", "Jure Leskovec"],
     2023, "arXiv (ICML 2024)", "2310.03302", "", "09_evaluation-benchmarks"),
    ("SciCode: A Research Coding Benchmark Curated by Scientists",
     ["Minyang Tian", "Luyu Gao", "Shizhuo Dylan Zhang", "et al."],
     2024, "arXiv (NeurIPS)", "2407.13168", "", "09_evaluation-benchmarks"),
    ("DiscoveryBench: Towards Data-Driven Discovery with Large Language Models",
     ["Bodhisattwa Prasad Majumder", "Harshit Surana", "Dhruv Agarwal", "et al."],
     2024, "arXiv", "2407.01725", "", "09_evaluation-benchmarks"),
    # --- 10 Data & knowledge infrastructure ---
    ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
     ["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "et al."],
     2020, "arXiv (NeurIPS)", "2005.11401", "", "10_data-knowledge-infra"),
    ("SciBERT: A Pretrained Language Model for Scientific Text",
     ["Iz Beltagy", "Kyle Lo", "Arman Cohan"],
     2019, "arXiv (EMNLP)", "1903.10676", "", "10_data-knowledge-infra"),
    ("PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
     ["Jakub Lála", "Odhran O'Donoghue", "Aleksandar Shtedritski", "et al."],
     2023, "arXiv", "2312.07559", "", "10_data-knowledge-infra"),
    ("OpenScholar: Synthesizing Scientific Literature with Retrieval-Augmented LMs",
     ["Akari Asai", "Jacqueline He", "Rulin Shao", "et al."],
     2024, "arXiv", "2411.14199", "", "10_data-knowledge-infra"),
    ("Structured information extraction from scientific text with large language models",
     ["Alexander Dunn", "John Dagdelen", "Nicholas Walker", "et al."],
     2022, "arXiv (Nature Communications)", "2212.05238", "", "10_data-knowledge-infra"),
    # --- 11 Overviews, surveys & position papers ---
    ("Scientific discovery in the age of artificial intelligence",
     ["Hanchen Wang", "Tianfan Fu", "Yuanqi Du", "et al.", "Marinka Zitnik"],
     2023, "Nature", "", "10.1038/s41586-023-06221-2", "11_overview-position"),
    ("Artificial Intelligence for Science in Quantum, Atomistic, and Continuum Systems",
     ["Xuan Zhang", "Limei Wang", "Jacob Helwig", "et al."],
     2023, "arXiv", "2307.08423", "", "11_overview-position"),
    ("Scientific Large Language Models: A Survey on Biological & Chemical Domains",
     ["Qiang Zhang", "Keyan Ding", "Tianwen Lv", "et al."],
     2024, "arXiv (ACM Computing Surveys)", "2401.14656", "", "11_overview-position"),
    ("Agentic AI for Scientific Discovery: A Survey of Progress, Challenges, and Future Directions",
     ["Mourad Gridach", "Jay Nanavati", "Khaldoun Zine El Abidine", "et al."],
     2025, "arXiv", "2503.08979", "", "11_overview-position"),
    # --- 35 Post-quantum cryptography, cryptanalysis and migration ---
    # The problem these schemes rest on, and how its concrete hardness is estimated.
    ("On Lattices, Learning with Errors, Random Linear Codes, and Cryptography",
     ["Oded Regev"],
     2009, "Journal of the ACM", "", "10.1145/1568318.1568324", "35_post-quantum-cryptography"),
    ("Classical Hardness of Learning with Errors",
     ["Zvika Brakerski", "Adeline Langlois", "Chris Peikert", "Oded Regev", "Damien Stehlé"],
     2013, "arXiv (STOC 2013)", "1306.0281", "", "35_post-quantum-cryptography"),
    ("On the concrete hardness of Learning with Errors",
     ["Martin R. Albrecht", "Rachel Player", "Sam Scott"],
     2015, "Journal of Mathematical Cryptology", "", "10.1515/jmc-2015-0016",
     "35_post-quantum-cryptography"),
    ("BKZ 2.0: Better Lattice Security Estimates",
     ["Yuanmi Chen", "Phong Q. Nguyen"],
     2011, "ASIACRYPT", "", "10.1007/978-3-642-25385-0_1", "35_post-quantum-cryptography"),
    # The standardised schemes.
    ("CRYSTALS-Kyber: A CCA-secure Module-Lattice-Based KEM",
     ["Joppe Bos", "Léo Ducas", "Eike Kiltz", "Tancrède Lepoint", "Vadim Lyubashevsky", "et al."],
     2018, "IEEE EuroS&P", "", "10.1109/EuroSP.2018.00032", "35_post-quantum-cryptography"),
    ("CRYSTALS-Dilithium: A Lattice-Based Digital Signature Scheme",
     ["Léo Ducas", "Eike Kiltz", "Tancrède Lepoint", "Vadim Lyubashevsky", "Peter Schwabe", "et al."],
     2018, "IACR TCHES", "", "10.46586/TCHES.V2018.I1.238-268", "35_post-quantum-cryptography"),
    ("The SPHINCS+ Signature Framework",
     ["Daniel J. Bernstein", "Andreas Hülsing", "Stefan Kölbl", "Ruben Niederhagen",
      "Joost Rijneveld", "Peter Schwabe"],
     2019, "ACM CCS", "", "10.1145/3319535.3363229", "35_post-quantum-cryptography"),
    # Machine-learning attacks on LWE: the literature behind this platform's lwe oracle.
    ("SALSA: Attacking Lattice Cryptography with Transformers",
     ["Emily Wenger", "Mingjie Chen", "François Charton", "Kristin Lauter"],
     2022, "arXiv (NeurIPS 2022)", "2207.04785", "", "35_post-quantum-cryptography"),
    ("SALSA PICANTE: a machine learning attack on LWE with binary secrets",
     ["Cathy Yuanchen Li", "Jana Sotáková", "Emily Wenger", "et al."],
     2023, "arXiv (ACM CCS 2023)", "2303.04178", "", "35_post-quantum-cryptography"),
    ("SALSA VERDE: a machine learning attack on Learning With Errors with sparse small secrets",
     ["Cathy Yuanchen Li", "Emily Wenger", "Zeyuan Allen-Zhu", "François Charton",
      "Kristin Lauter"],
     2023, "arXiv (NeurIPS 2023)", "2306.11641", "", "35_post-quantum-cryptography"),
    ("The cool and the cruel: separating hard parts of LWE secrets",
     ["Niklas Nolte", "Mohamed Malhou", "Emily Wenger", "et al."],
     2024, "arXiv", "2403.10328", "", "35_post-quantum-cryptography"),
    # Where sparse secrets are actually deployed, and therefore where these attacks bite.
    ("On the Feasibility and Impact of Standardising Sparse-secret LWE Parameter Sets for "
     "Homomorphic Encryption",
     ["Benjamin R. Curtis", "Rachel Player"],
     2019, "ACM WAHC", "", "", "35_post-quantum-cryptography"),
    # The defensive side: implementation countermeasures.
    ("Masking Kyber: First- and Higher-Order Implementations",
     ["Joppe W. Bos", "Marc Gourjon", "Joost Renes", "Tobias Schneider",
      "Christine van Vredendaal"],
     2021, "IACR TCHES", "", "", "35_post-quantum-cryptography"),
]


def landmark_record(entry):
    title, authors, year, venue, arxiv_id, doi, _cat = entry
    url = (
        f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id
        else (f"https://doi.org/{doi}" if doi else "")
    )
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "abstract": "",
        "venue": venue,
        "url": url,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "citations": None,
        "source": "curated",
        "landmark": True,
    }


def seed_landmarks(index):
    for entry in LANDMARKS:
        merge(index, landmark_record(entry), entry[6])
    return len(LANDMARKS)


# ---------------------------------------------------------------------------
# HTTP helper with retries
# ---------------------------------------------------------------------------
# How fetch() treats an HTTP error code. Kept as tables so a live check of what a source really
# answers when it throttles (arXiv's choice between 429, 503 and 403 is unverified) changes one line.
BLOCKED_CODES = frozenset({401, 403, 407})    # access refused (proxy, auth): retrying cannot help
RATELIMIT_CODES = frozenset({429})            # throttled: return at once so the breaker sees it
RETRY_AFTER_CODES = frozenset({503})          # overloaded: retry after Retry-After, else 'ratelimit'
RETRY_AFTER_CAP = 30.0                        # longest Retry-After honoured, in seconds


def _retry_after(err):
    """Seconds from a numeric Retry-After header, or None (absent, a date, or not a number)."""
    try:
        v = float((getattr(err, "headers", None) or {}).get("Retry-After"))
    except (TypeError, ValueError, AttributeError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def fetch(url: str, retries: int = 3, timeout: int = 30, base_delay: float = 1.5):
    """Return (text, status), status one of 'ok', 'ratelimit', 'blocked', 'error'.

    HTTP 401/403/407 -> 'blocked' at once (no retry). 429 -> 'ratelimit' at once. 503 is retried,
    waiting min(Retry-After, 30) s when the header is a number (else the backoff), and ends
    'ratelimit' if no attempt succeeds. Any other 4xx -> 'error' at once. Other 5xx, timeouts and
    other exceptions are retried with a backoff of base_delay * attempt, and end 'error'. There is
    no sleep after the last attempt. The deadline bounds every attempt: none starts with
    FETCH_MARGIN + 1 s or less left, its timeout is at most the time left minus FETCH_MARGIN, and a
    backoff sleep that would cross that budget ends the retries instead."""
    last, exhausted = None, "error"
    for attempt in range(retries):
        budget = time_left() - FETCH_MARGIN
        if budget <= 1:
            last = last or "deadline reached before the request"
            break
        delay = base_delay * (attempt + 1)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=min(timeout, budget)) as r:
                return r.read().decode("utf-8", "replace"), "ok"
        except urllib.error.HTTPError as e:  # type: ignore[attr-defined]
            last = e
            if e.code in RATELIMIT_CODES:
                return None, "ratelimit"
            if e.code in BLOCKED_CODES:
                print(f"  warning: blocked (HTTP {e.code}): {url[:90]}...", file=sys.stderr)
                return None, "blocked"
            if e.code in RETRY_AFTER_CODES:
                exhausted = "ratelimit"
                wait = _retry_after(e)
                if wait is not None:
                    delay = min(wait, RETRY_AFTER_CAP)
            elif 400 <= e.code < 500:
                exhausted = "error"
                break
        except Exception as e:  # noqa: BLE001 - best-effort collector
            last = e
        if attempt + 1 >= retries or delay >= time_left() - FETCH_MARGIN - 1:
            break
        time.sleep(delay)
    print(f"  warning: fetch failed: {url[:90]}... ({last})", file=sys.stderr)
    return None, exhausted


_STATUS_RANK = {"ok": 0, "error": 1, "ratelimit": 2, "blocked": 3}


def _worst(*statuses):
    """The most severe fetch status: blocked > ratelimit > error > ok (an unknown status counts as
    error)."""
    return max(statuses, key=lambda st: _STATUS_RANK.get(st, 1), default="ok")


# ---------------------------------------------------------------------------
# Normalization / dedup
# ---------------------------------------------------------------------------
def norm_title(t: str) -> str:
    """Title key: NFKC-normalised, case-folded, every non-word character (and '_') removed. Letters
    and digits of every script survive, so a Chinese or Greek title is not reduced to '' (or 'Ψ-Net'
    to 'net') and then confused with another paper's title."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t or "").casefold())


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _place(rec: dict, key: str, value, after: str):
    """Set rec[key] = value. A key the record does not have yet goes directly after `after` (at the
    end when `after` is absent), so the keys a record is written with keep one order however they
    were added; an existing key keeps its place."""
    if key in rec or after not in rec:
        rec[key] = value
        return
    items = list(rec.items())
    rec.clear()
    for k, v in items:
        rec[k] = v
        if k == after:
            rec[key] = value


def _set_abstract(rec: dict, text: str, source):
    """Store `text` as the record's abstract together with where it came from: 'abstract_source'
    is set to `source` (directly after 'abstract') when both are non-empty and removed otherwise,
    so the key never describes a text the record no longer holds."""
    rec["abstract"] = text
    if text and source:
        _place(rec, "abstract_source", source, "abstract")
    else:
        rec.pop("abstract_source", None)


def _plausible_year(y):
    """`y` as a publication year (an int, or a string of digits) between 1900 and next year in UTC,
    else None: a source's future or placeholder date is not stored as the paper's year."""
    import datetime as _dt
    if isinstance(y, str) and y.strip().isdigit():
        y = int(y.strip())
    if not isinstance(y, int) or isinstance(y, bool):
        return None
    # The ceiling is read in UTC, so a run started on New Year's Eve west of UTC stores the same
    # year as the same run on a machine where the new year has already begun.
    return y if 1900 <= y <= _dt.datetime.now(_dt.timezone.utc).year + 1 else None


# An arXiv id from an abs URL: new style (2503.08979) or old style with its archive
# (solv-int/9901001), without the version suffix.
ARXIV_ABS_ID = re.compile(r"arxiv\.org/abs/(.+?)(?:v\d+)?$")


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIVNS = "{http://arxiv.org/schemas/atom}"


# Words dropped from a query before its terms are used by the bioRxiv/medRxiv matcher and the
# on-topic gate (_query_terms, terms of 4+ characters only).
ARXIV_STOP = {
    "a", "an", "the", "of", "for", "and", "to", "with", "in", "on", "end",
    "via", "using", "based", "from", "data",
}
# Function words dropped from an arXiv query (_arxiv_terms). 'data' and 'end' are content words in
# queries such as "machine learning data assimilation" and "end-to-end", so they stay.
ARXIV_QUERY_STOP = (ARXIV_STOP - {"data", "end"}) | {
    "are", "as", "at", "by", "can", "do", "how", "into", "is", "its", "or", "our", "their", "this",
    "that", "these", "we", "what", "when", "where", "which", "why",
}
ARXIV_MAX_TERMS = 6


def _arxiv_terms(query: str):
    """The terms search_arxiv ANDs together, lower-cased, in query order, at most ARXIV_MAX_TERMS.

    Characters other than letters, digits, '_', whitespace, '-' and '+' become spaces (so
    'AlphaEvolve:' gives 'alphaevolve'), and the query is split on whitespace and hyphens. A
    one-character token is dropped; a two-character one is kept only when the query writes it in
    capitals or it holds a digit (AI, ML, RL, 3D, but not 'co' or 'of'). ARXIV_QUERY_STOP words and
    repeats are dropped. With more than ARXIV_MAX_TERMS left, GENERIC_TERMS members are removed
    from the end first, then the list is cut."""
    cleaned = re.sub(r"[^\w\s\-+]", " ", query or "")
    terms = []
    for tok in re.split(r"[\s\-]+", cleaned):
        low = tok.lower()
        if len(tok) < 2 or (len(tok) == 2 and not (tok.isupper() or any(c.isdigit() for c in tok))):
            continue
        if low in ARXIV_QUERY_STOP or low in terms:
            continue
        terms.append(low)
    i = len(terms) - 1
    while len(terms) > ARXIV_MAX_TERMS and i >= 0:
        if terms[i] in GENERIC_TERMS:
            del terms[i]
        i -= 1
    return terms[:ARXIV_MAX_TERMS]


def search_arxiv(query: str, max_results: int = 100, recent: bool = False, start: int = 0):
    """One request. `recent=True` sorts newest-first (the up-to-date pass); default is relevance.
    `start` pages through the result list (the terms are ANDed, so a later page still matches all).
    arXiv reports a bad request in-band, as an entry whose id is under /api/errors: such entries are
    never stored, and a feed holding nothing else returns ([], 'error')."""
    # arXiv exact-phrase matching is brittle; AND the meaningful terms instead.
    terms = _arxiv_terms(query)
    if not terms:
        return [], "ok"
    expr = " AND ".join(f"all:{t}" for t in terms)
    q = urllib.parse.quote(expr)
    sort = "submittedDate" if recent else "relevance"
    url = (
        f"https://export.arxiv.org/api/query?search_query={q}"
        f"&start={start}&max_results={max_results}&sortBy={sort}&sortOrder=descending"
    )
    return _arxiv_feed(url)


def _arxiv_feed(url: str):
    """(records, status) for one arXiv API request: in-band error entries are skipped, and a feed
    holding nothing else, or a body that is not XML, is ([], 'error')."""
    raw, status = fetch(url, base_delay=3.0)
    if not raw:
        return [], status                       # "ratelimit" and "blocked" reach run_phase
    out, errors = [], 0
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return [], "error"
    for e in root.findall(f"{ATOM}entry"):
        aid = (e.findtext(f"{ATOM}id") or "").strip()
        if "/api/errors" in aid:
            errors += 1
            continue
        m = ARXIV_ABS_ID.search(aid)
        arxiv_id = m.group(1) if m else aid
        title = clean(e.findtext(f"{ATOM}title"))
        if not title:
            continue
        summary = clean(e.findtext(f"{ATOM}summary"))
        published = (e.findtext(f"{ATOM}published") or "")[:10]
        authors = [clean(a.findtext(f"{ATOM}name")) for a in e.findall(f"{ATOM}author")]
        prim = e.find(f"{ARXIVNS}primary_category")
        cat = prim.get("term") if prim is not None else ""
        rec = {
            "title": title,
            "authors": [a for a in authors if a][:12],
            "year": _plausible_year(published[:4]),
            "abstract": summary,
            "venue": f"arXiv ({cat})" if cat else "arXiv",
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "doi": "",
            "arxiv_id": arxiv_id,
            "citations": None,
            "source": "arxiv",
        }
        _set_abstract(rec, summary, "arxiv")
        out.append(rec)
    if errors and not out:
        return [], "error"
    return out, "ok"


def _title_phrase(title: str) -> str:
    """A title with every character other than letters, digits, '_' and spaces replaced by a space,
    for a quoted phrase search (a ':' or '"' inside the phrase would change the query's syntax)."""
    return " ".join(re.sub(r"[^\w\s]", " ", title or "").split())


def search_arxiv_title(title: str):
    """(records, status) for an exact-title lookup: ti:"<title>" as a phrase, 5 results. The caller
    keeps only results whose title is the same (_same_title). The phrase syntax is from arXiv's API
    documentation and has not been exercised against the live service from this project."""
    phrase = _title_phrase(title)
    if not phrase:
        return [], "ok"
    q = urllib.parse.quote(f'ti:"{phrase}"')
    return _arxiv_feed(f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results=5")


def search_arxiv_deep(query: str, pages: int, sleep_s: float = 3.0):
    """Relevance pass over up to `pages` pages of 100. A page is only requested when the one before
    it came back full and at least 30 s of the deadline are left, so a narrow query still costs one
    request."""
    out, status = [], "ok"
    for page in range(max(1, pages)):
        if page:
            if time_left() < 30:
                break
            _pause(sleep_s)
        recs, status = search_arxiv(query, start=100 * page)
        out += recs
        if status != "ok" or len(recs) < 100:
            break
    return out, status


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------
def reconstruct_abstract(inv: dict) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return clean(" ".join(pos[i] for i in sorted(pos)))


def _openalex_work(w):
    """One OpenAlex work as a record, or None when it has no title."""
    title = clean(w.get("title") or w.get("display_name") or "")
    if not title:
        return None
    authors = [
        clean((a.get("author") or {}).get("display_name") or "")
        for a in (w.get("authorships") or [])
    ]
    loc = (w.get("primary_location") or {}).get("source") or {}
    venue = clean(loc.get("display_name") or "") if loc else ""
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    ids = w.get("ids") or {}
    arxiv_id = ""
    # Only the values of `ids` are scanned for an arxiv.org/abs/ URL (the landing URL is not read).
    # A DataCite arXiv DOI (10.48550/arXiv.<id>) is turned into the arXiv id later, by merge().
    for v in ids.values():
        if isinstance(v, str) and "arxiv.org/abs/" in v:
            mm = ARXIV_ABS_ID.search(v.strip())
            if mm:
                arxiv_id = mm.group(1)
    rec = {
        "title": title,
        "authors": [a for a in authors if a][:12],
        "year": _plausible_year(w.get("publication_year")),
        "abstract": "",
        "venue": venue or "(unknown venue)",
        "url": w.get("doi") or w.get("id") or "",
        "doi": doi,
        "arxiv_id": arxiv_id,
        "citations": w.get("cited_by_count", 0),
        "source": "openalex",
    }
    _set_abstract(rec, reconstruct_abstract(w.get("abstract_inverted_index")), "openalex")
    return rec


def _openalex_page(url: str):
    """Return (records, status). The status is fetch()'s ('ratelimit' and 'blocked' reach the
    circuit breaker), or 'error' for a body that is not a JSON object with a results list. A single
    work that does not parse is skipped, not the page."""
    raw, status = fetch(url, retries=2, base_delay=2.0)
    if not raw:
        return [], status
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [], "error"
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return [], "error"
    out = []
    for w in results:
        try:
            rec = _openalex_work(w)
        except (ValueError, TypeError, AttributeError):
            continue
        if rec:
            out.append(rec)
    return out, "ok"


def search_openalex(query: str, recent_pass: bool = True):
    """Return (records, status): the worst status of its requests (blocked > ratelimit > error > ok),
    so the caller's breaker sees a refused or throttled pass. The 2025+ pass is skipped after a
    'blocked' or 'ratelimit' answer and when under 30 s of the deadline are left."""
    base = "https://api.openalex.org/works"
    common = "per-page=50" + _contact()
    q = urllib.parse.quote(query)
    results = []
    # Pass A: relevance (default ordering) -> classics + on-topic.
    recs, status = _openalex_page(f"{base}?search={q}&{common}")
    results += recs
    # Pass B: recent work (2025+), still in relevance order. It used to sort newest-first, which
    # returned whatever was published last among loose full-text matches (measured 2026-11-12:
    # 60% of one day's additions were dated 2026 and about a quarter had nothing to do with the query).
    if recent_pass and status not in ("ratelimit", "blocked") and time_left() >= 30:
        _pause(0.6)
        recs, st = _openalex_page(
            f"{base}?search={q}&filter=from_publication_date:2025-01-01&{common}"
        )
        results += recs
        status = _worst(status, st)
    kept = [r for r in results if on_topic(r, [query])]
    GATE_DROPPED["openalex"] += len(results) - len(kept)
    return kept, status


def search_openalex_title(title: str):
    """(records, status) for an exact-title lookup: filter=title.search:<title>, 5 results, not
    passed through the on-topic gate (the caller keeps only results whose title is the same,
    _same_title). The filter syntax is from OpenAlex's documentation and has not been exercised
    against the live service from this project."""
    phrase = _title_phrase(title)
    if not phrase:
        return [], "ok"
    q = urllib.parse.quote(phrase)
    return _openalex_page(f"https://api.openalex.org/works?filter=title.search:{q}&per-page=5{_contact()}")


# ---------------------------------------------------------------------------
# Semantic Scholar (Graph API, keyless shared pool: ~1 req/s, 429s are routine)
# ---------------------------------------------------------------------------
S2 = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,abstract,year,venue,authors,externalIds,citationCount,url"


def _s2_record(p: dict):
    title = clean(p.get("title") or "")
    if not title:
        return None
    ext = p.get("externalIds") or {}
    doi = (ext.get("DOI") or "").lower()
    arxiv_id = ext.get("ArXiv") or ""
    pmid = str(ext.get("PubMed") or "")
    rec = {
        "title": title,
        "authors": [clean(a.get("name") or "") for a in (p.get("authors") or [])
                    if isinstance(a, dict) and a.get("name")][:12],
        "year": _plausible_year(p.get("year")),
        "abstract": "",
        "venue": clean(p.get("venue") or "") or "(unknown venue)",
        "url": (f"https://doi.org/{doi}" if doi else f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id
                else p.get("url") or ""),
        "doi": doi,
        "arxiv_id": arxiv_id,
        "pmid": pmid,
        "citations": p.get("citationCount"),
        "source": "semanticscholar",
    }
    _set_abstract(rec, clean(p.get("abstract") or ""), "s2")
    return rec


def search_semantic_scholar(query: str, recent_pass: bool = True):
    """Return (records, status). Two passes: relevance over all years, then 2025+ only. The status
    is the worst of the passes (blocked > ratelimit > error > ok; a body that is not a JSON object
    with a data list is 'error'). The second pass is skipped after a 'blocked' or 'ratelimit'
    answer and when under 30 s of the deadline are left. A single record that does not parse is
    skipped."""
    out, status = [], "ok"
    passes = [""] + (["&year=2025-"] if recent_pass else [])
    for n, extra in enumerate(passes):
        if n and (status in ("ratelimit", "blocked") or time_left() < 30):
            break
        url = (f"{S2}/paper/search?query={urllib.parse.quote(query)}&limit=100"
               f"&fields={S2_FIELDS}{extra}")
        raw, st = fetch(url, retries=2, base_delay=3.0)
        if not raw:
            status = _worst(status, st)
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        data = (payload.get("data") or []) if isinstance(payload, dict) else None
        if not isinstance(data, list):
            status = _worst(status, "error")
            continue
        for p in data:
            try:
                rec = _s2_record(p)
            except (ValueError, TypeError, AttributeError):
                continue
            if rec:
                out.append(rec)
        _pause(1.2)
    return out, status


def backfill_abstracts(records, deadline_at, batch: int = 400):
    """Fill empty abstracts from Semantic Scholar's batch endpoint (DOI / arXiv / PMID lookups); a
    filled record gets abstract_source 's2'.
    Stops when under 15 s are left before `deadline_at` (each request's timeout is capped at the
    time left minus 5 s) and on an HTTP 429, 401, 403 or 407 answer; either way the number of
    targets not asked is printed. Returns the number of abstracts filled."""
    targets = [r for r in records if not (r.get("abstract") or "").strip()
               and (r.get("doi") or r.get("arxiv_id") or r.get("pmid"))]
    print(f"  {len(targets)} papers lack an abstract; asking Semantic Scholar in batches of {batch}...")
    filled = 0
    for i in range(0, len(targets), batch):
        remaining = deadline_at - time.monotonic()
        if remaining < 15:
            print(f"  stopped at the deadline: skipped {len(targets) - i} of {len(targets)} targets")
            break
        chunk = targets[i:i + batch]
        ids = [("DOI:" + r["doi"]) if r.get("doi") else ("ARXIV:" + r["arxiv_id"]) if r.get("arxiv_id")
               else ("PMID:" + r["pmid"]) for r in chunk]
        body = json.dumps({"ids": ids}).encode("utf-8")
        req = urllib.request.Request(f"{S2}/paper/batch?fields=abstract,externalIds", data=body,
                                     headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=min(60, remaining - 5)) as resp:
                got = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:  # type: ignore[attr-defined]
            if e.code in RATELIMIT_CODES | BLOCKED_CODES:
                print(f"  stopped on HTTP {e.code}: skipped {len(targets) - i} of {len(targets)} targets")
                break
            print(f"  warning: backfill batch failed ({e}); continuing", file=sys.stderr)
            _pause(3)
            continue
        except Exception as e:  # noqa: BLE001 - best effort
            print(f"  warning: backfill batch failed ({e}); continuing", file=sys.stderr)
            _pause(3)
            continue
        for r, p in zip(chunk, got if isinstance(got, list) else []):
            if isinstance(p, dict) and (p.get("abstract") or "").strip():
                _set_abstract(r, clean(p["abstract"]), "s2")
                filled += 1
        _pause(1.5)
    return filled


# ---------------------------------------------------------------------------
# PubMed E-utilities (keyless: <=3 req/s). Biomedical journals arXiv never sees.
# ---------------------------------------------------------------------------
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PM_COMMON = "db=pubmed&tool=ai4science-collector" + _contact("email")


def _pubmed_ids(term: str, extra: str = "", retmax: int = 50):
    """(ids, status) from esearch. The status is fetch()'s, or 'error' for a body that does not
    parse or that carries an error instead of a result: PubMed answers a failed search with HTTP
    200 and {"esearchresult": {"ERROR": ...}}, which is no evidence that nothing matched."""
    url = (f"{EUTILS}/esearch.fcgi?{PM_COMMON}&term={urllib.parse.quote(term)}"
           f"&retmax={retmax}&sort=relevance&retmode=json{extra}")
    raw, status = fetch(url, retries=2, base_delay=1.0)
    if not raw:
        return [], status
    try:
        res = json.loads(raw)["esearchresult"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return [], "error"
    if not isinstance(res, dict) or "ERROR" in res:
        return [], "error"
    ids = res.get("idlist", [])
    return (ids, "ok") if isinstance(ids, list) else ([], "error")


def _pm_text(el):
    return clean("".join(el.itertext())) if el is not None else ""


def _pm_record(title, abstract, year, venue, authors, doi, pmid):
    rec = {
        "title": title.rstrip("."),
        "authors": authors[:12],
        "year": year,
        "abstract": "",
        "venue": venue or "(unknown venue)",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else (f"https://doi.org/{doi}" if doi else ""),
        "doi": doi,
        "arxiv_id": "",
        "pmid": pmid,
        "citations": None,
        "source": "pubmed",
    }
    _set_abstract(rec, abstract, "pubmed")
    return rec


def _pm_ids(id_list):
    """(doi, pmid) from an ArticleIdList element: the FIRST 'doi' and 'pubmed' ids."""
    doi = pmid = ""
    for aid in id_list.findall("ArticleId") if id_list is not None else []:
        if aid.get("IdType") == "doi" and not doi:
            doi = (aid.text or "").strip().lower()
        elif aid.get("IdType") == "pubmed" and not pmid:
            pmid = (aid.text or "").strip()
    return doi, pmid


def _pm_year(node):
    """The electronic publication year (ArticleDate DateType=Electronic), else PubDate/Year, else
    the first 19xx/20xx year in a free-text MedlineDate ('Winter 2025'); None when there is none.
    A print issue dated ahead (PubDate 2027 for an article published online in 2025) is not taken
    over the electronic date."""
    y = node.findtext(".//ArticleDate[@DateType='Electronic']/Year") or node.findtext(".//PubDate/Year") or ""
    if not y.strip().isdigit():
        m = re.search(r"(?:19|20)\d\d", node.findtext(".//PubDate/MedlineDate") or "")
        y = m.group(0) if m else ""
    return int(y) if y.strip().isdigit() else None


def _pm_authors(node):
    out = []
    for a in node.findall(".//AuthorList/Author"):
        last, fore = a.findtext("LastName") or "", a.findtext("ForeName") or ""
        if last:
            out.append(clean(f"{fore} {last}"))
    return out


def _pubmed_fetch(pmids, books: bool = False):
    """(records, status) for PubMed ids via efetch. The status is fetch()'s ('ok', 'ratelimit',
    'error', ...), or 'error' for a response that does not parse, that carries an ERROR element
    (PubMed answers a failed efetch with HTTP 200 and <eFetchResult><ERROR>...), or that holds no
    PubmedArticle element for a non-empty id list (and, with books=True, no PubmedBookArticle
    either); records are [] unless 'ok'. With books=True, PubmedBookArticle entries (books and
    chapters) are parsed too and carry 'book': True; otherwise they are skipped, so a response
    holding only book entries is 'ok' with no records."""
    if not pmids:
        return [], "ok"
    url = f"{EUTILS}/efetch.fcgi?{PM_COMMON}&id={','.join(pmids)}&retmode=xml"
    raw, status = fetch(url, retries=2, base_delay=1.0, timeout=60)
    if not raw:
        return [], status
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return [], "error"
    articles = root.findall(".//PubmedArticle")
    book_articles = root.findall(".//PubmedBookArticle")
    if root.tag == "ERROR" or root.find("ERROR") is not None \
            or not (articles or book_articles):         # an error page, not an empty answer
        return [], "error"
    out = []
    for art in articles:
        title = _pm_text(art.find(".//ArticleTitle"))
        if not title:
            continue
        abstract = clean(" ".join("".join(a.itertext()) for a in art.findall(".//Abstract/AbstractText")))
        # The article's OWN ids only (PubmedData/ArticleIdList). ".//ArticleIdList" also matched
        # every ReferenceList/Reference/ArticleIdList, so an article with a reference list was
        # filed under a CITED paper's DOI/PMID, giving a wrong citation key + URL and merging it
        # into that paper.
        doi, pmid = _pm_ids(art.find("PubmedData/ArticleIdList"))
        if not doi:      # some records carry the DOI only on the article element itself
            for el in art.findall("MedlineCitation/Article/ELocationID"):
                if el.get("EIdType") == "doi" and el.get("ValidYN") != "N":
                    doi = (el.text or "").strip().lower()
                    break
        pmid = pmid or (art.findtext("MedlineCitation/PMID") or "").strip()
        out.append(_pm_record(title, abstract, _pm_year(art), clean(art.findtext(".//Journal/Title") or ""),
                              _pm_authors(art), doi, pmid))
    if books:
        for art in book_articles:
            doc = art.find("BookDocument")
            if doc is None:
                continue
            title = _pm_text(doc.find("ArticleTitle")) or _pm_text(doc.find("Book/BookTitle"))
            if not title:
                continue
            abstract = clean(" ".join("".join(a.itertext()) for a in doc.findall("Abstract/AbstractText")))
            doi, pmid = _pm_ids(art.find("PubmedBookData/ArticleIdList"))
            pmid = pmid or (doc.findtext("PMID") or "").strip()
            rec = _pm_record(title, abstract, _pm_year(doc),
                             clean(doc.findtext("Book/Publisher/PublisherName") or ""),
                             _pm_authors(doc), doi, pmid)
            rec["book"] = True
            out.append(rec)
    return out, "ok"


# A correction, retraction or comment carries the title of the paper it is about ("Correction:
# <title>"); it is a different PubMed article and must never be taken for the paper itself.
NOTICE_PREFIX = re.compile(r"^\W*(correction|author correction|publisher correction|corrigendum|erratum|"
                           r"retraction|retraction note|expression of concern|comment on|reply to|"
                           r"response to)\b", re.IGNORECASE)


def _same_title(a: str, b: str) -> bool:
    """Strict title match for id verification: never when exactly one of the two is a notice
    (correction, retraction, comment, reply ...) about the other; otherwise equal normalised
    titles, or a SequenceMatcher ratio of at least 0.93 when both are 20+ characters. There is
    no substring shortcut."""
    if bool(NOTICE_PREFIX.match(a or "")) != bool(NOTICE_PREFIX.match(b or "")):
        return False
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return False
    return na == nb or (min(len(na), len(nb)) >= 20
                        and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.93)


def _pm_url(r, old_doi: str = ""):
    """Point a record's URL at its (now trusted) ids if the URL was derived from the old ones."""
    u = r.get("url") or ""
    if r.get("source") == "pubmed" or u.startswith("https://pubmed.ncbi.nlm.nih.gov/") \
            or (old_doi and u == f"https://doi.org/{old_doi}"):
        r["url"] = (f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/" if r.get("pmid")
                    else (f"https://doi.org/{r['doi']}" if r.get("doi") else ""))


def _abstract_differs(stored: str, own: str) -> bool:
    """True when the stored abstract is empty or not PubMed's (difflib ratio below 0.5 on the first
    600 normalised characters)."""
    a, b = norm_title(stored)[:600], norm_title(own)[:600]
    return not a or difflib.SequenceMatcher(None, a, b).ratio() < 0.5


def repair_pubmed_ids(records, deadline_at, sleep_s: float = 0.4, batch: int = 150):
    """Re-verify every stored PMID against PubMed, fix ids taken from a reference list, and fix the
    abstracts that came with them.

    Records collected before the parser fix above may carry a CITED paper's PMID/DOI, and merges on
    such an id gave them that paper's abstract. Verification: fetch each stored PMID (books
    included); if PubMed's title for it matches the record (_same_title), the PMID is the record's
    own (`confirmed`): PubMed's DOI replaces a possibly reference-derived one. Otherwise the ids are
    known wrong: the record's title is searched in PubMed and the ids of a matching article (an
    identical normalised title preferred over a near match) are adopted (`repaired`). A known-wrong
    record is `cleared` (PMID, and a DOI from the same reference list, set to '') only when its
    title search answered 'ok' and, if it found candidates, fetching them answered 'ok' too: a
    missing identifier is honest, a wrong one makes the platform cite the wrong paper, but a failed
    search is no evidence. Known-wrong records whose search was rate-limited, failed, or cut off by
    the deadline are left untouched and counted as `unsearched`; records PubMed could not be asked
    about at all are `unchecked`.

    Abstracts: when a record's PMID is confirmed or repaired and PubMed has an abstract that the
    stored one is not (empty, or difflib ratio below 0.5 on the first 600 normalised characters),
    PubMed's abstract is adopted (`abstract_fixed`, abstract_source 'pubmed'). Then any other record without a PMID verified
    in this run, whose abstract (200+ normalised characters) is identical to one of those verified
    abstracts and whose title is not the same paper's, has its abstract set to '' (`abstract_cleared`).
    Returns the stats dict."""
    stats = {"with_pmid": 0, "confirmed": 0, "repaired": 0, "cleared": 0, "unchecked": 0,
             "unsearched": 0, "abstract_fixed": 0, "abstract_cleared": 0}
    have = [r for r in records if str(r.get("pmid") or "").isdigit()]
    stats["with_pmid"] = len(have)
    owners = []                                            # (record, PubMed's abstract) verified here
    wrong = []                                             # [(record, doi PubMed has for the wrong PMID)]

    def _own_abstract(r, g):
        own = g.get("abstract") or ""
        if own and _abstract_differs(r.get("abstract") or "", own):
            _set_abstract(r, own, "pubmed")
            stats["abstract_fixed"] += 1
        owners.append((r, own))

    for i in range(0, len(have), batch):
        chunk = have[i:i + batch]
        if time.monotonic() > deadline_at - 30:
            stats["unchecked"] += len(have) - i
            break
        recs, status = _pubmed_fetch([str(r["pmid"]) for r in chunk], books=True)
        got = {g["pmid"]: g for g in recs} if status == "ok" else {}
        time.sleep(sleep_s)
        if not got:                                        # request failed: no evidence either way
            stats["unchecked"] += len(chunk)
            continue
        for r in chunk:
            g = got.get(str(r["pmid"]))
            if g is None:
                stats["unchecked"] += 1
            elif _same_title(g["title"], r["title"]):
                old = r.get("doi") or ""
                if g["doi"] or r.get("source") == "pubmed":
                    r["doi"] = g["doi"]                    # the article's own DOI (or none)
                _pm_url(r, old)
                _own_abstract(r, g)
                stats["confirmed"] += 1
            else:
                wrong.append((r, g["doi"]))
        print(f"  verified {min(i + batch, len(have))}/{len(have)} PMIDs "
              f"({stats['confirmed']} own, {len(wrong)} from a reference list)")

    def _clear(r, ref_doi):
        old = r.get("doi") or ""
        r["pmid"] = ""
        if r.get("source") == "pubmed" or (old and old == ref_doi):
            r["doi"] = ""                                  # came from the same reference list
        _pm_url(r, old)

    consec_rl, searching = 0, True
    for j in range(0, len(wrong), 20):
        group = wrong[j:j + 20]
        found = {}                                         # id(record) -> candidate ids; absent = not searched
        cand_ids = []
        for r, _ in group:
            if not searching or time.monotonic() > deadline_at - 30:
                searching = False
                break
            ids, status = _pubmed_ids(f"{r['title']}[Title]", retmax=3)
            time.sleep(sleep_s)
            if status in ("ratelimit", "blocked"):
                consec_rl += 1
                if consec_rl >= 6:
                    print("  warning: PubMed rate-limited: leaving the remaining wrong ids unsearched")
                    searching = False
                    break
                time.sleep(5 * consec_rl)
                continue
            consec_rl = 0
            if status != "ok":
                continue
            found[id(r)] = ids
            cand_ids += [x for x in ids if x not in cand_ids]
        cands, fstatus = _pubmed_fetch(cand_ids) if cand_ids else ([], "ok")
        if cand_ids:
            time.sleep(sleep_s)
        for r, ref_doi in group:
            if id(r) not in found:                         # search not made or failed: no evidence
                stats["unsearched"] += 1
                continue
            nt = norm_title(r["title"])
            ok = [g for g in cands if g["pmid"] and _same_title(g["title"], r["title"])]
            hit = next((g for g in ok if norm_title(g["title"]) == nt), ok[0] if ok else None)
            if hit is not None:
                old = r.get("doi") or ""
                r["pmid"] = hit["pmid"]
                if hit["doi"] or r.get("source") == "pubmed" or old == ref_doi:
                    r["doi"] = hit["doi"]
                _pm_url(r, old)
                _own_abstract(r, hit)
                stats["repaired"] += 1
            elif found[id(r)] and fstatus != "ok":         # candidates exist but could not be read
                stats["unsearched"] += 1
            else:
                _clear(r, ref_doi)                         # known wrong, real article not found
                stats["cleared"] += 1
        if j % 200 == 0:
            print(f"  re-resolved {min(j + 20, len(wrong))}/{len(wrong)} wrong ids "
                  f"({stats['repaired']} repaired, {stats['cleared']} cleared, "
                  f"{stats['unsearched']} unsearched)")

    # A verified abstract held by another, differently titled record without a verified PMID came
    # from a merge on a borrowed id: it is that other paper's text, not this one's.
    verified = {id(r) for r, _ in owners}
    by_abs = {}
    for r, own in owners:
        if not own:                                        # PubMed has no abstract: nothing verified
            continue
        for text in {r.get("abstract") or "", own}:
            key = norm_title(text)
            if len(key) >= 200:
                by_abs.setdefault(key, r)
    if by_abs:
        for r in records:
            if id(r) in verified:
                continue
            owner = by_abs.get(norm_title(r.get("abstract") or ""))
            if owner is not None and not _same_title(owner["title"], r.get("title") or ""):
                _set_abstract(r, "", None)
                stats["abstract_cleared"] += 1
    return stats


def search_pubmed(query: str, recent_pass: bool = True, retmax: int | None = None):
    """Return (records, status): relevance over all years + a last-18-months pass. The status is
    the worst of every esearch and efetch request (blocked > ratelimit > error > ok), so a
    rate-limited efetch reaches the circuit breaker. A 'ratelimit' or 'blocked' answer stops the
    query: no further request is sent and the records fetched so far are returned with it.
    `retmax` is the number of PubMed ids per request; main() passes the validated
    AI4SCI_PUBMED_RETMAX, and a direct call without it reads (and validates) that variable."""
    if retmax is None:
        retmax = _env_int("AI4SCI_PUBMED_RETMAX", 50, 1)
    ids, status = _pubmed_ids(query, retmax=retmax)
    if status in ("ratelimit", "blocked"):
        return [], status
    _pause(0.4)
    if recent_pass:
        more, st = _pubmed_ids(query, extra="&datetype=pdat&reldate=540", retmax=retmax)
        status = _worst(status, st)
        if st in ("ratelimit", "blocked"):
            return [], status
        ids = list(dict.fromkeys(ids + more))
        _pause(0.4)
    recs = []
    for i in range(0, len(ids), 150):               # efetch takes ids in the URL: keep it short
        got, st = _pubmed_fetch(ids[i:i + 150])
        recs += got
        status = _worst(status, st)
        if st in ("ratelimit", "blocked"):
            break                                   # stop asking: the breaker needs to see this
        _pause(0.4)
    return recs, status


# ---------------------------------------------------------------------------
# bioRxiv / medRxiv (no keyword search: pull the recent window by date, then keyword-match
# each preprint against the biomedical categories' queries).
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _query_terms(query: str) -> frozenset:
    """The query's lower-cased words of 4+ characters, ARXIV_STOP words dropped. Memoised per query
    string (the off-topic prune and the re-filing pass ask for the same 1,500 or so queries tens of
    thousands of times); a frozenset, so a caller cannot change the cached value."""
    return frozenset(t for t in re.split(r"[\s\-]+", query.lower())
                     if t not in ARXIV_STOP and len(t) > 3)


AI_SIGNALS = ("machine learning", "deep learning", "neural network", "language model", "transformer",
              "diffusion model", "foundation model", "artificial intelligence", "generative model",
              "graph neural", "reinforcement learning", "large language", "alphafold", "protein language")


# OpenAlex `search` also matches a work's full text, so it returns papers whose title and abstract
# never mention the query. A record is on topic when its title+abstract carries an AI signal (a
# pattern anchored at a word start, so 'ai' inside 'Hawai-i' or 'llm' inside 'hallmark' is not one;
# the AI_SIGNALS phrases may run on, as in 'transformers'; 'gpt' alone counts anywhere, as in
# 'ChatGPT') OR at least half of some query's terms as whole words (a plural 's'/'es' allowed), at
# least one of them outside GENERIC_TERMS. Measured 2026-11-25 on the stored corpus (67,713 records,
# built-in queries plus every branch-queries*.json file): 686 of 41,829 arXiv records (1.6%) and 421
# of 13,470 PubMed records (3.1%) fail it, and 126 of 8,798 OpenAlex-only records (1.4%), all of
# which passed the earlier substring gate (the failures of that gate had already been pruned). In a
# hand check of 25 of those 126, 21 had no AI-for-science content and 4 did (automated conjecturing,
# a simulation framework, a knowledge-graph build, multimodal models for materials reasoning), so
# run AI4SCI_PRUNE_OFFTOPIC=1 only after reading what it would drop. It is a floor, not a relevance
# model: a record that passes can still be misfiled, and 'transformer' still admits
# power-transformer papers.
ON_TOPIC_SIGNALS = tuple(re.compile(p) for p in (
    *(r"\b" + re.escape(s) for s in AI_SIGNALS),
    r"\bai\b", r"\b\w{0,6}llms?\b", r"gpt", r"\bgenerative ai\b", r"\bml\b", r"\bsciml\b",
    r"\brandom forests?\b", r"\bxgboost\b", r"\bconvolutional\b", r"\bgradient boosting\b",
    r"\bsupport vector machines?\b",
))
GATE_DROPPED = {"openalex": 0}


@functools.lru_cache(maxsize=None)
def _gate_terms(query: str) -> frozenset:
    """The query terms the on-topic gate counts: _query_terms with punctuation stripped from each
    end ('alphaevolve:' -> 'alphaevolve'), still 4+ characters. Memoised per query string, like
    _query_terms."""
    out = set()
    for t in _query_terms(query):
        t = re.sub(r"^\W+|\W+$", "", t)
        if len(t) > 3:
            out.add(t)
    return frozenset(out)


# Compiled whole-word pattern of each gate term, built on first use. The stored queries hold about
# 2,300 distinct terms, more than re's own 512-entry cache, which then recompiled them over and over.
_TERM_PATTERNS = {}


def _term_pattern(term: str):
    pat = _TERM_PATTERNS.get(term)
    if pat is None:
        pat = _TERM_PATTERNS[term] = re.compile(r"\b" + re.escape(term) + r"(?:s|es)?\b")
    return pat


def _terms_hit(text: str, query: str) -> bool:
    """True when at least half of the query's gate terms (and at least 2) occur in `text` as whole
    words, a plural 's'/'es' allowed ('behavior' does not match 'behavioral'), and at least one of
    the matched terms is not in GENERIC_TERMS (a text that shares only 'machine learning model'
    with a query is not tied to it)."""
    terms = _gate_terms(query)
    if not terms:
        return False
    hit = {t for t in terms if _term_pattern(t).search(text)}
    return len(hit) >= max(2, int(0.5 * len(terms) + 0.999)) and bool(hit - GENERIC_TERMS)


def on_topic(rec: dict, queries) -> bool:
    text = f" {rec.get('title') or ''} {rec.get('abstract') or ''} ".lower()
    return any(p.search(text) for p in ON_TOPIC_SIGNALS) or any(_terms_hit(text, q) for q in queries)


def prune_off_topic(records, extra_by_cat=None):
    """Split stored records into (kept, dropped). Only records OpenAlex alone vouches for can be
    dropped: a landmark, a record another source also returned (its 'sources' list names another
    source, or it has an arXiv id or a PMID), is always kept. The test is on_topic against every
    query of the record's categories, built-in and from `extra_by_cat`."""
    extra_by_cat = extra_by_cat or {}
    kept, dropped = [], []
    for r in records:
        if set(r.get("sources") or [r.get("source")]) != {"openalex"} or r.get("landmark") \
                or r.get("arxiv_id") or r.get("pmid"):
            kept.append(r)
            continue
        qs = [q for c in (r.get("categories") or [])
              for q in list(CATEGORIES.get(c, {}).get("queries", [])) + list(extra_by_cat.get(c, []))]
        (kept if on_topic(r, qs) else dropped).append(r)
    return kept, dropped


# Words every ML abstract contains. They count towards "is this an AI paper" but say nothing about
# which field it belongs to: with them in the tally, "deep learning protein structure prediction"
# matched any abstract saying "deep learning ... prediction", and bioRxiv/medRxiv preprints were
# filed under 4.2 categories each on average (201 of 1,860 under all eight biomedical ones).
GENERIC_TERMS = {"machine", "learning", "deep", "neural", "network", "networks", "model", "models",
                 "modeling", "language", "large", "transformer", "transformers", "diffusion",
                 "foundation", "artificial", "intelligence", "generative", "graph", "reinforcement",
                 "prediction", "predicting", "predictive", "analysis", "method", "methods", "approach",
                 "framework", "learned", "training", "computational", "automated", "driven"}


def _match_categories(text: str, cats, limit: int = 2):
    """Categories a preprint belongs to, best match first, at most `limit`.
    A preprint is kept at all when it carries an AI signal AND >=50% of some query's terms occur in
    its text (measured 2026-10-24: ~1 in 30 recent bioRxiv preprints mention ML; without the AI gate
    a 50% term match pulls in a third of plain biology). Among the categories that pass, the ranking
    is by the share of the query's field-specific terms (GENERIC_TERMS excluded) found in the text."""
    text = text.lower()
    if not any(sig in text for sig in AI_SIGNALS):
        return []
    scored = []
    for cat in cats:
        best = None
        for q in CATEGORIES[cat]["queries"]:
            terms = _query_terms(q)
            hit = sum(1 for t in terms if t in text)
            if not terms or hit < max(2, int(0.5 * len(terms) + 0.999)):
                continue
            topical = terms - GENERIC_TERMS
            share = (sum(1 for t in topical if t in text) / len(topical)) if topical else 0.0
            cand = (share, hit / len(terms))
            if best is None or cand > best:
                best = cand
        if best is not None:
            scored.append((best, cat))
    scored.sort(key=lambda x: (-x[0][0], -x[0][1], x[1]))
    return [cat for _, cat in scored[:limit]]


# bioRxiv/medRxiv DOIs since December 2019 embed the posting date: 10.1101/2025.07.29.667369 (the
# 10.64898 prefix follows the same pattern). The API's `date` is that of the version found in the
# window, so a 2025 preprint revised in 2026 was stored as 2026.
RXIV_DOI_DATE = re.compile(r"^10\.(?:1101|64898)/(\d{4})\.\d{2}\.\d{2}\.")


def _rxiv_year(doi: str, date: str = ""):
    """Year of a bioRxiv/medRxiv preprint: the one in its DOI when the DOI embeds a posting date,
    else the first four characters of `date` when they are digits, else None; a year outside
    _plausible_year's range is None too."""
    m = RXIV_DOI_DATE.match((doi or "").strip().lower())
    if m:
        return _plausible_year(m.group(1))
    head = (date or "")[:4] if isinstance(date, str) else ""
    return _plausible_year(head) if head.isdigit() else None


def refile_rxiv(records, limit: int = 2):
    """Re-derive the biomedical categories of stored bioRxiv/medRxiv records with the capped matcher
    (they were assigned before the cap existed), and correct their year to the one their DOI embeds
    (offline; a DOI without a date leaves the year as stored). Categories outside the biomedical set,
    which only another source's query can have added, are kept. Returns the number of records
    changed (in categories, year or both)."""
    bio = [c for c in CATEGORIES if c.startswith(BIOMED_CATS)]
    changed = 0
    for r in records:
        if r.get("source") not in ("biorxiv", "medrxiv"):
            continue
        touched = False
        y = _rxiv_year(r.get("doi") or "")          # no date argument: only a DOI-embedded year
        if y is not None and y != r.get("year"):
            r["year"] = y
            touched = True
        best = _match_categories(f"{r.get('title') or ''} {r.get('abstract') or ''}", bio, limit)
        if best:
            keep = sorted(set(best) | {c for c in (r.get("categories") or []) if not c.startswith(BIOMED_CATS)})
            if keep != sorted(r.get("categories") or []):
                r["categories"] = keep
                touched = True
        changed += touched
    return changed


def _rxiv_fields(server: str, p: dict) -> dict:
    """One bioRxiv/medRxiv API entry as a record (no subject or category check). The entry's
    'license' (for example 'cc_by' or 'cc_no'), when it is a non-empty string, is stored as the
    record's license; a non-empty abstract gets abstract_source `server`."""
    doi = (p.get("doi") or "").lower()
    authors = p.get("authors") if isinstance(p.get("authors"), str) else ""
    rec = {
        "title": clean(p.get("title") or ""),
        "authors": [clean(a) for a in authors.split(";") if a.strip()][:12],
        "year": _rxiv_year(doi, p.get("date") or ""),
        "abstract": "",
        "venue": f"{server} ({p.get('category')})",
        "url": f"https://doi.org/{doi}" if doi else "",
        "doi": doi,
        "arxiv_id": "",
        "pmid": "",
        "citations": None,
        "source": server,
    }
    _set_abstract(rec, clean(p.get("abstract") or ""), server)
    lic = p.get("license")
    if isinstance(lic, str) and lic.strip():
        rec["license"] = lic.strip()
    return rec


def _rxiv_record(server: str, p: dict, cats):
    """(record, matched categories) for one bioRxiv/medRxiv entry, or None when it is outside the
    server's subjects, has no title or matches no category. The record carries the entry's licence
    (see _rxiv_fields)."""
    subjects = BIORXIV_SUBJECTS if server == "biorxiv" else MEDRXIV_SUBJECTS
    if (p.get("category") or "").lower() not in subjects:
        return None
    title, abstract = clean(p.get("title") or ""), clean(p.get("abstract") or "")
    matched = _match_categories(title + " " + abstract, cats)
    if not title or not matched:
        return None
    return _rxiv_fields(server, p), matched


def fetch_rxiv_recent(server: str, days: int, max_pages: int, cats):
    """Walk /details/{server}/{from}/{to}/{cursor} over the last `days` days (in the server's own
    order; none is requested); return [(record, [cats])].

    The walk ends when the cursor reaches messages[0].total, or, when no total is given, at an empty
    page or one shorter than the previous full page; else at `max_pages`, under 20 s of the deadline,
    a failed request or a body that is not a JSON object. It prints why it ended ('complete', 'page
    cap', 'deadline', 'fetch error (<status>)', 'bad payload') and how many entries it read. A single
    entry that does not parse is skipped."""
    import datetime as _dt
    to = _dt.date.today()
    frm = to - _dt.timedelta(days=days)
    out, cursor, prev_full, pages = [], 0, 0, 0
    why = "page cap"
    while True:
        if pages >= max_pages:
            break
        if time_left() < 20:
            why = "deadline"
            break
        url = f"https://api.biorxiv.org/details/{server}/{frm}/{to}/{cursor}"
        raw, status = fetch(url, retries=2, base_delay=2.0, timeout=60)
        pages += 1
        if not raw:
            why = f"fetch error ({status})"
            break
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = None
        coll = (data.get("collection") or []) if isinstance(data, dict) else None
        if not isinstance(coll, list):
            why = "bad payload"
            break
        if not coll:
            why = "complete"
            break
        for p in coll:
            try:
                got = _rxiv_record(server, p, cats) if isinstance(p, dict) else None
            except (ValueError, TypeError, AttributeError):
                continue
            if got:
                out.append(got)
        cursor += len(coll)
        try:
            total = int((data.get("messages") or [{}])[0].get("total"))
        except (TypeError, ValueError, AttributeError, IndexError, KeyError):
            total = None                         # unknown: follow pages until a short or empty one
        if total is not None and cursor >= total:
            why = "complete"
            break
        if total is None and prev_full and len(coll) < prev_full:
            why = "complete"
            break
        prev_full = max(prev_full, len(coll))
        _pause(0.5)
    print(f"  {server} walk ended: {why} ({cursor} entries read over {pages} page(s))")
    return out

# ---------------------------------------------------------------------------
# Crossref citation enrichment (works when OpenAlex is rate-limited).
# Crossref gives `is-referenced-by-count` per DOI; a record without a DOI is title-searched and
# takes a count only from a row whose title is near-identical (title_sim >= 0.9) and whose year
# is within 1. Enrichment adds citation counts only, never an identifier: a DOI adopted from a
# title search would decide identity in the next run's merge. Requests are paced and stop after
# 3 rate-limited (or blocked) answers in a row.
# ---------------------------------------------------------------------------
def title_sim(a: str, b: str) -> float:
    """SequenceMatcher ratio of the normalised titles (0.0 when either is empty). There is no
    substring shortcut: 'Deep learning' is not a near match for 'Deep learning for X'."""
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def crossref_by_doi(doi: str):
    """(citation count or None, fetch status) for a DOI."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}?" + _contact().lstrip("&")
    raw, status = fetch(url, retries=2, base_delay=1.0, timeout=25)
    if not raw:
        return None, status
    try:
        return json.loads(raw)["message"].get("is-referenced-by-count"), "ok"
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None, "error"


def _crossref_year(item):
    try:
        y = item["issued"]["date-parts"][0][0]
    except (KeyError, IndexError, TypeError):
        return None
    return y if isinstance(y, int) and not isinstance(y, bool) else None


def crossref_by_title(title: str, year=None):
    """({'citations': count} or None, fetch status). Of the top 3 rows, the one with the most
    similar title is accepted only at title_sim >= 0.9 and, when both years are known, a year
    difference of at most 1. No DOI is returned."""
    url = (
        "https://api.crossref.org/works?rows=3"
        f"&query.bibliographic={urllib.parse.quote(title)}"
        f"&select=title,DOI,is-referenced-by-count,issued{_contact()}"
    )
    raw, status = fetch(url, retries=2, base_delay=1.0, timeout=25)
    if not raw:
        return None, status
    try:
        items = [it for it in json.loads(raw)["message"]["items"] if isinstance(it, dict)]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None, "error"
    if not items:
        return None, "ok"
    best = max(items, key=lambda it: title_sim(title, (it.get("title") or [""])[0]))
    if title_sim(title, (best.get("title") or [""])[0]) < 0.9:
        return None, "ok"
    ry = _crossref_year(best)
    if isinstance(year, int) and ry is not None and abs(year - ry) > 1:
        return None, "ok"
    return {"citations": best.get("is-referenced-by-count")}, "ok"


def enrich_crossref(records, deadline_at):
    """Fill missing citation counts from Crossref; returns how many were filled. One worker paced
    at 1 s per request without AI4SCI_CONTACT (the shared public pool), two workers at 0.1 s with
    it (the polite pool). After 3 rate-limited or blocked answers in a row, and once under 30 s are
    left before `deadline_at`, the remaining targets are skipped, and the number skipped is
    printed."""
    targets = [r for r in records if not isinstance(r.get("citations"), int)]
    print(f"  {len(targets)} papers lack citations; querying Crossref...")
    pace, workers = (0.1, 2) if MAILTO else (1.0, 1)
    stop, lock = threading.Event(), threading.Lock()
    state = {"streak": 0, "skipped": 0}

    def work(r):
        if stop.is_set() or deadline_at - time.monotonic() < 30:
            with lock:
                state["skipped"] += 1
            return r, None
        time.sleep(pace)
        if r.get("doi"):
            c, status = crossref_by_doi(r["doi"])
        else:
            res, status = crossref_by_title(r["title"], r.get("year"))
            c = res["citations"] if res else None
        with lock:
            if status in ("ratelimit", "blocked"):
                state["streak"] += 1
                if state["streak"] >= 3:
                    stop.set()
            else:
                state["streak"] = 0
        return r, c

    n = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for r, c in ex.map(work, targets):
            if isinstance(c, int) and not isinstance(c, bool):
                r["citations"] = c
                n += 1
    if state["skipped"]:
        why = "rate limit" if stop.is_set() else "deadline"
        print(f"  skipped {state['skipped']} of {len(targets)} targets ({why})")
    return n


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------
# DOI registrants of preprint servers and repositories. A paper's preprint DOI and its journal DOI
# differ, so two different DOIs contradict identity only when neither is one of these.
PREPRINT_DOI_PREFIXES = ("10.48550/", "10.1101/", "10.64898/", "10.21203/", "10.2139/ssrn", "10.13140/",
                         "10.55277/researchhub", "10.36227/techrxiv", "10.26434/chemrxiv",
                         "10.20944/preprints", "10.5281/zenodo", "10.31219/osf", "10.31234/osf",
                         "10.22541/")
DATACITE_ARXIV = re.compile(r"^10\.48550/arxiv\.(.+?)(v\d+)?$", re.IGNORECASE)


def _ids(rec: dict):
    """(doi, arxiv, pmid) of a record, normalised: DOI lower-cased; arXiv id lower-cased without a
    version suffix, taken from a DataCite arXiv DOI (10.48550/arXiv.<id>) when the field is empty;
    PMID as a string. A missing id is ''."""
    doi = str(rec.get("doi") or "").strip().lower()
    arxiv = re.sub(r"v\d+$", "", str(rec.get("arxiv_id") or "").strip().lower())
    if not arxiv:
        m = DATACITE_ARXIV.match(doi)
        if m:
            arxiv = m.group(1)
    return doi, arxiv, str(rec.get("pmid") or "").strip()


def _hard_keys(ids):
    doi, arxiv, pmid = ids
    return [k + v for k, v in (("doi:", doi), ("arx:", arxiv), ("pmid:", pmid)) if v]


def _year(r):
    y = r.get("year")
    return y if isinstance(y, int) and not isinstance(y, bool) else None


def _compatible(existing: dict, rec: dict) -> bool:
    """Whether two records with the same normalised title may be the same paper. Any contradiction
    says no: two different arXiv ids, two different PMIDs, two different DOIs of which neither is a
    preprint DOI, years more than 2 apart, or a short (< 12 characters) title such as 'Editorial'
    while either record has an identifier that could have said who it is."""
    ed, ea, ep = _ids(existing)
    rd, ra, rp = _ids(rec)
    if (ea and ra and ea != ra) or (ep and rp and ep != rp):
        return False
    if ed and rd and ed != rd and not ed.startswith(PREPRINT_DOI_PREFIXES) \
            and not rd.startswith(PREPRINT_DOI_PREFIXES):
        return False
    ey, ry = _year(existing), _year(rec)
    if ey is not None and ry is not None and abs(ey - ry) > 2:
        return False
    if len(norm_title(rec.get("title"))) < 12 and (ed or ea or ep or rd or ra or rp):
        return False
    return True


def _sources(rec: dict) -> set:
    return {s for s in (rec.get("sources") or [rec.get("source")]) if s}


def merge(into: dict, rec: dict, category: str):
    """Add `rec` under `category` to the dedup index `into` (key -> record; one record under several
    keys), merging it into a record that is the same paper.

    Identity: the keys 'doi:', 'arx:' and 'pmid:' (normalised by _ids, so a DataCite arXiv DOI is
    the arXiv id too) are looked up in that order; the first hit is a HARD match. Otherwise the title
    slots 'ttl:<norm>', 'ttl:<norm>#2', ... are walked and the first record that _compatible accepts
    is a TITLE match. Otherwise `rec` becomes a new record, registered under its hard keys and the
    first free title slot, with an empty arxiv_id filled from a DataCite arXiv DOI.

    Merging: the category and source(s) are added; a landmark marks the record and supplies its
    venue; citations become the larger count; the incoming abstract replaces an empty one, or a
    shorter one on a HARD match only (a title match never replaces a non-empty abstract), and its
    abstract_source moves with it (dropped when the incoming record has none); an empty license is
    filled from the incoming record; an empty
    doi / arxiv_id / pmid is filled only when no other record owns that id, so an id never ends up
    on two records; an empty url and an '(unknown venue)' are filled. A record that bridges two
    existing records (a DOI of one, an arXiv id of the other) does not join them. Everything else
    (title, authors, year, source) stays as the first-seen record had it."""
    ids = _ids(rec)
    hard = _hard_keys(ids)
    existing = next((into[k] for k in hard if k in into), None)
    match = "hard" if existing is not None else None
    if existing is None:
        nt = norm_title(rec.get("title"))
        n, slot = 1, "ttl:" + nt
        while slot in into:
            if _compatible(into[slot], rec):
                existing, match = into[slot], "title"
                break
            n += 1
            slot = f"ttl:{nt}#{n}"
    if existing is None:
        if ids[1] and not rec.get("arxiv_id"):
            rec["arxiv_id"] = ids[1]                       # from a DataCite arXiv DOI
        rec["categories"] = {category}
        rec["sources"] = _sources(rec)
        rec.pop("_keys", None)
        rec.setdefault("landmark", False)
        for k in hard + [slot]:
            into[k] = rec
        return
    existing["categories"].add(category)
    existing["sources"] |= _sources(rec)
    if rec.get("landmark"):
        existing["landmark"] = True
        if rec.get("venue"):                               # prefer the curated venue for landmarks
            existing["venue"] = rec["venue"]
    counts = [c for c in (existing.get("citations"), rec.get("citations"))
              if isinstance(c, int) and not isinstance(c, bool)]
    if counts:
        existing["citations"] = max(counts)
    old_abs, new_abs = existing.get("abstract") or "", rec.get("abstract") or ""
    if new_abs and (not old_abs or (match == "hard" and len(new_abs) > len(old_abs))):
        _set_abstract(existing, new_abs, rec.get("abstract_source"))
    if rec.get("license") and not existing.get("license"):
        _place(existing, "license", rec["license"], "source")
    for field_name, prefix, value in (("doi", "doi:", ids[0]), ("arxiv_id", "arx:", ids[1]),
                                      ("pmid", "pmid:", ids[2])):
        if value and not existing.get(field_name) and into.get(prefix + value, existing) is existing:
            existing[field_name] = value
    if not existing.get("url") and rec.get("url"):
        existing["url"] = rec["url"]
    if rec.get("venue") and (existing.get("venue") or "").startswith("(unknown"):
        existing["venue"] = rec["venue"]
    for k in hard:
        into.setdefault(k, existing)


SHARD_SIZE = 10000      # papers per corpus file: about 19 MB each, far below GitHub's 100 MB limit


SHARD_RE = re.compile(r"papers-(\d{4,})\.json")


def _corpus_dir(out):
    """The corpus directory a reader or writer works on: `out` when given, else OUT (looked up at
    call time, so a caller or test that rebinds OUT is followed)."""
    return OUT if out is None else Path(out)


def _shards(out=None):
    """[(number, path)] of the numbered shards in the corpus directory (OUT unless `out` is given),
    in integer order. Only names that match papers-NNNN.json exactly count: a copy such as
    papers-0001-backup.json, or a half-written papers-0001.json.tmp, is not part of the corpus."""
    found = []
    for f in _corpus_dir(out).glob("papers-*.json"):
        m = SHARD_RE.fullmatch(f.name)
        if m:
            found.append((int(m.group(1)), f))
    return sorted(found, key=lambda nf: (nf[0], nf[1].name))


def corpus_files(src=None):
    """The files holding the stored corpus in OUT (or in `src` when given), in order: a single
    papers.json if one is present (the
    layout before 2026-11, read once and then migrated to shards), otherwise the numbered shards
    papers-0001.json, papers-0002.json, ... in integer order.

    Stops the run (SystemExit) when the set is not one the collector can safely rewrite: papers.json
    beside numbered shards (reading one and writing back would delete the other), or shard numbers
    that are not exactly 1..N (a missing or duplicated shard would be read as a smaller corpus)."""
    src = _corpus_dir(src)
    single = src / "papers.json"
    shards = _shards(src)
    if single.exists() and shards:
        raise SystemExit(
            f"{single} and {len(shards)} numbered shard(s) ({shards[0][1].name} ...) both exist; the "
            f"collector would read only one and then delete the other. Move one of them out of {src} "
            "before re-running.")
    if single.exists():
        return [single]
    for want, (num, f) in enumerate(shards, 1):
        if num != want:
            problem = (f"duplicate shard number {num} ({f.name})" if num < want
                       else f"papers-{want:04d}.json is missing")
            raise SystemExit(
                f"{src}: the corpus shards must be numbered 1..N without gaps, but {problem}; "
                "restore it (git checkout -- papers/) before re-running")
    return [f for _, f in shards]


def read_shard(f):
    """The records of one corpus file (a path from corpus_files). An unreadable file, or one that is
    not a JSON list of records, stops the run: reading it as 'a smaller corpus' would make the next
    write delete the rest."""
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:                 # ValueError covers JSON and UTF-8 decode errors
        raise SystemExit(f"{f}: unreadable corpus shard ({e}); restore it "
                         "(git checkout -- papers/) before re-running") from e
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise SystemExit(f"{f}: unreadable corpus shard (not a JSON list of records); restore it "
                         "(git checkout -- papers/) before re-running")
    return data


def read_corpus(src=None):
    """Every stored record in OUT (or in the corpus directory `src` when given), in order; files are
    only read. Stops the run as corpus_files and read_shard do (a gap in the shard numbers, an
    unreadable file)."""
    out = []
    for f in corpus_files(src):
        out += read_shard(f)
    return out


def _write_durable(path, body: str):
    with path.open("w", encoding="utf-8") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())


def write_corpus(records, out=None):
    """Write the corpus into OUT (or into the directory `out` when given) as shards of SHARD_SIZE,
    one record per line (still a JSON array per file, so a diff shows whole papers).

    Every shard is first written in full to papers-NNNN.json.tmp (flushed and synced); only then
    are the temp files renamed onto the real names, in ascending order. A run killed while writing
    leaves the stored corpus as it was. Afterwards removes numbered shards past the new end and the
    old single papers.json; any other file (a backup copy, say) is left alone."""
    out = _corpus_dir(out)
    for f in out.glob("papers-*.json.tmp"):            # left by a run killed mid-write
        f.unlink()
    n = max(1, -(-len(records) // SHARD_SIZE))
    staged = []
    for i in range(n):
        chunk = records[i * SHARD_SIZE:(i + 1) * SHARD_SIZE]
        body = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in chunk) + "\n]\n"
        final = out / f"papers-{i + 1:04d}.json"
        tmp = final.with_name(final.name + ".tmp")
        _write_durable(tmp, body)
        staged.append((tmp, final))
    for tmp, final in staged:
        os.replace(tmp, final)
    for num, f in _shards(out):
        if num > n:
            f.unlink()
    (out / "papers.json").unlink(missing_ok=True)


def load_existing(index, records=None):
    """Seed the dedup index from a prior run so collection accumulates: from `records` when given
    (the maintenance modes' already-read corpus), else from the stored shards. Returns 0 only when
    there is no stored corpus yet; a damaged one stops the run (see read_corpus)."""
    if records is None:
        records = read_corpus()
    no_cat = unknown_cat = 0
    for r in records:
        cats = r.get("categories") or ["11_overview-position"]
        if not r.get("categories"):
            no_cat += 1
        elif any(c not in CATEGORIES for c in cats):
            unknown_cat += 1
        base = {k: v for k, v in r.items() if k != "categories"}      # a stored 'sources' passes through
        for c in cats:
            merge(index, dict(base), c)
    if no_cat or unknown_cat:
        print(f"  note: {no_cat} stored record(s) had no category (filed under 11_overview-position); "
              f"{unknown_cat} carry a category id not in CATEGORIES")
    return len(records)


def _query_key(category: str, query: str):
    """Duplicate key of a (category, query) pair: case, extra spaces and hyphens ('end-to-end' and
    'end to end') do not make a query different."""
    return category, " ".join(query.lower().replace("-", " ").split())


def _query_items(path: str):
    """[(category, query, landmark)] from a JSON list of {"category", "query"[, "landmark"]} objects
    ('' -> []), duplicates (_query_key) dropped. Every item must be an object whose 'query' is a
    non-empty string and whose 'landmark', when present, is true or false; anything else stops the
    run with the item's index, because a null query would be searched as the string 'None' and a
    missing one silently skipped. An unknown category is an error, not a silent drop: a typo would
    otherwise spend the whole rate-limited run collecting papers that are then filed nowhere."""
    if not path:
        return []
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise SystemExit(f"{path}: expected a JSON list of {{category, query}} objects")
    out, seen = [], set()
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise SystemExit(f"{path}: item {i} is not an object ({it!r:.60})")
        raw_q = it.get("query")
        q = " ".join(raw_q.split()) if isinstance(raw_q, str) else ""
        if not q:
            raise SystemExit(f"{path}: item {i} has no query string (query={raw_q!r:.60})")
        lm = it.get("landmark", False)
        if not isinstance(lm, bool):
            raise SystemExit(f"{path}: item {i} has landmark={lm!r}; use true or false")
        cat = str(it.get("category", "")).strip()
        if cat not in CATEGORIES:
            raise SystemExit(f"AI4SCI_QUERIES: unknown category {cat!r} (query {q!r})")
        key = _query_key(cat, q)
        if key not in seen:
            seen.add(key)
            out.append((cat, q, lm))
    return out


def load_extra_queries(path: str, include_titles: bool = True):
    """[(category, query)] from a query file (see _query_items for what it must hold). Items marked
    "landmark": true are exact titles of named papers; include_titles=False leaves them out (main()
    runs them as exact-title lookups instead, see run_title_phase)."""
    return [(c, q) for c, q, lm in _query_items(path) if include_titles or not lm]


def load_title_queries(path: str):
    """[(category, title)] for the items of a query file marked "landmark": true."""
    return [(c, q) for c, q, lm in _query_items(path) if lm]


# ---------------------------------------------------------------------------
# Re-fetching abstracts by stored identifier (AI4SCI_REFETCH_ABSTRACTS)
# ---------------------------------------------------------------------------
# A public copy of the corpus is distributed with every abstract blanked; its directory holds this
# marker file (both written by tools/export_public_corpus.py). AI4SCI_PRUNE_OFFTOPIC and
# AI4SCI_REFILE_RXIV judge a record by its title+abstract, so they refuse a corpus that carries it.
# A re-fetch run with every re-fetch source enabled that leaves no target unsearched removes it
# (main).
PUBLIC_MARKER = "PUBLIC_EXPORT.json"
REFETCH_MODES = ("empty", "all")
REFETCH_ORDER = ("arxiv", "pubmed", "biorxiv", "openalex")     # biorxiv covers medRxiv too
# arXiv documents no cap on id_list, only on max_results (2,000 per call); a reply on its API list
# suggests about 200 ids per request because of URL length. 100 keeps the URL well under that.
ARXIV_ID_BATCH = 100
PUBMED_ID_BATCH = 150           # efetch takes the ids in the URL, as in repair_pubmed_ids
# OpenAlex combines up to 100 values with '|' in one filter (older documentation said 50). A list
# request is charged per request, not per DOI, so a full batch is the cheapest use of the keyless
# daily budget; 50 stays inside both documented limits.
OPENALEX_DOI_BATCH = 50
REFETCH_BREAKER = 4             # rate-limited answers in a row that end a source's pass
RXIV_SERVERS = ("biorxiv", "medrxiv")
RXIV_DOI = re.compile(r"^10\.(?:1101|64898)/")
ARXIV_ID_FORMAT = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[a-z]{2})?/\d{7})$")


def public_marker():
    """Path of the abstract-free marker in the corpus directory."""
    return OUT / PUBLIC_MARKER


def fetch_arxiv_ids(ids):
    """(records, status) for arXiv ids via the API's id_list (one request; max_results is the
    number of ids, since its default of 10 would cut a longer list)."""
    if not ids:
        return [], "ok"
    q = urllib.parse.quote(",".join(ids), safe=",/")
    return _arxiv_feed(f"https://export.arxiv.org/api/query?id_list={q}&max_results={len(ids)}")


def fetch_rxiv_doi(server: str, doi: str):
    """(records, status) for one bioRxiv/medRxiv DOI via /details/{server}/{doi}/na/json. The API
    lists every version of the preprint; the record is built from the highest version (the last
    entry when versions are not numbers) and carries its licence. An empty collection is ([], 'ok');
    a body that is not a JSON object with a collection list is ([], 'error')."""
    url = f"https://api.biorxiv.org/details/{server}/{urllib.parse.quote(doi, safe='/')}/na/json"
    raw, status = fetch(url, retries=2, base_delay=2.0, timeout=60)
    if not raw:
        return [], status
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [], "error"
    coll = data.get("collection") if isinstance(data, dict) else None
    if not isinstance(coll, list):
        return [], "error"
    entries = [p for p in coll if isinstance(p, dict)]
    if not entries:
        return [], "ok"

    def version(p):
        try:
            return int(p.get("version"))
        except (TypeError, ValueError):
            return -1
    best = max(enumerate(entries), key=lambda ie: (version(ie[1]), ie[0]))[1]
    try:
        rec = _rxiv_fields(server, best)
    except (ValueError, TypeError, AttributeError):
        return [], "error"
    return ([rec] if rec["title"] else []), "ok"


def fetch_openalex_dois(dois):
    """(records, status) for DOIs via one OpenAlex request, filter=doi:<a>|<b>|..., abstracts
    rebuilt from the inverted index (reconstruct_abstract). Not passed through the on-topic gate."""
    if not dois:
        return [], "ok"
    q = "|".join(urllib.parse.quote(d, safe="/") for d in dois)
    per_page = min(200, 2 * len(dois))       # room for a DOI that two works share
    return _openalex_page(f"https://api.openalex.org/works?filter=doi:{q}&per-page={per_page}{_contact()}")


def _rxiv_server(r):
    """'biorxiv' or 'medrxiv' when the record was recorded on one (its source, sources or venue)."""
    for s in [r.get("source")] + list(r.get("sources") or []):
        if s in RXIV_SERVERS:
            return s
    venue = str(r.get("venue") or "").lower()
    return next((s for s in RXIV_SERVERS if venue.startswith(s)), None)


def _refetch_plan(r, sources):
    """[(source, key)] the record can be re-fetched by, in the order they are tried: its arXiv id,
    its PMID, its bioRxiv/medRxiv DOI on the server it was recorded on, then its DOI on OpenAlex.
    Only sources in `sources` are listed. An arXiv id that is not in arXiv's id format, and a DOI
    holding ',' or '|' (OpenAlex's filter separators), are not asked for."""
    doi, arxiv, pmid = _ids(r)
    plan = []
    if "arxiv" in sources and ARXIV_ID_FORMAT.match(arxiv):
        plan.append(("arxiv", arxiv))
    if "pubmed" in sources and pmid.isdigit():
        plan.append(("pubmed", pmid))
    server = _rxiv_server(r)
    if "biorxiv" in sources and server and RXIV_DOI.match(doi):
        plan.append(("biorxiv", (server, doi)))
    if "openalex" in sources and doi and not any(c in doi for c in ",|"):
        plan.append(("openalex", doi))
    return plan


def _refetch_pass(name, keys, ask, batch, sleep_s):
    """Ask `ask(chunk) -> ({key: record}, status)` for `keys` in chunks of `batch`, paced by
    `sleep_s`. Returns (answers {key: record}, unanswered set of keys). A chunk that did not answer
    'ok' is unanswered. 'blocked' ends the pass at once; 'ratelimit' backs off 5 s per answer in a
    row and ends it after REFETCH_BREAKER; other failures end it after ERROR_BREAKER in a row; under
    30 s of the deadline it stops. Every key not asked is unanswered."""
    got, unanswered = {}, set()
    consec_rl = consec_err = 0
    for i in range(0, len(keys), batch):
        chunk = keys[i:i + batch]
        if time_left() < 30:
            print(f"  {name}: deadline reached, {len(keys) - i} of {len(keys)} not asked")
            unanswered.update(keys[i:])
            break
        answers, status = ask(chunk)
        if status == "ok":
            consec_rl = consec_err = 0
            got.update(answers)
            _pause(sleep_s)
            continue
        unanswered.update(chunk)
        rest = keys[i + batch:]
        if status == "blocked":
            print(f"  warning: {name}: access refused; {len(rest)} more not asked")
            unanswered.update(rest)
            break
        if status == "ratelimit":
            consec_rl, consec_err = consec_rl + 1, 0
            if consec_rl >= REFETCH_BREAKER:
                print(f"  warning: {name}: rate-limited {consec_rl} times in a row; {len(rest)} more not asked")
                unanswered.update(rest)
                break
            _pause(5 * consec_rl)
        else:
            consec_rl, consec_err = 0, consec_err + 1
            if consec_err >= ERROR_BREAKER:
                print(f"  warning: {name}: {consec_err} failed requests in a row; {len(rest)} more not asked")
                unanswered.update(rest)
                break
            _pause(sleep_s)
    return got, unanswered


def _ask_arxiv(chunk):
    recs, status = fetch_arxiv_ids(chunk)
    return {_ids(g)[1]: g for g in recs if _ids(g)[1]}, status


def _ask_pubmed(chunk):
    recs, status = _pubmed_fetch(chunk, books=True)
    return {str(g.get("pmid") or ""): g for g in recs if g.get("pmid")}, status


def _ask_rxiv(chunk):
    (server, doi), = chunk
    recs, status = fetch_rxiv_doi(server, doi)
    return {(server, doi): g for g in recs}, status


def _ask_openalex(chunk):
    recs, status = fetch_openalex_dois(chunk)
    return {g["doi"]: g for g in recs if g.get("doi")}, status


REFETCH_ASK = {"arxiv": (_ask_arxiv, ARXIV_ID_BATCH), "pubmed": (_ask_pubmed, PUBMED_ID_BATCH),
               "biorxiv": (_ask_rxiv, 1), "openalex": (_ask_openalex, OPENALEX_DOI_BATCH)}
REFETCH_SLEEP = {"arxiv": 8.0, "pubmed": 0.4, "biorxiv": 0.5, "openalex": 0.6}


def refetch_abstracts(records, mode: str, sources, sleeps=None, write=None):
    """Re-fetch abstracts of stored records by their identifiers, in place. Returns the stats dict.

    Targets: mode 'empty' takes records whose abstract is blank, 'all' every record; either way only
    records with an identifier a source in `sources` can be asked by (_refetch_plan; the others are
    counted `no_source`). Sources run one after another in REFETCH_ORDER: arXiv by id_list, PubMed
    by efetch, bioRxiv/medRxiv by DOI (one request each), OpenAlex by DOI in OR-batches, each paced
    by `sleeps` (REFETCH_SLEEP by default) and stopped by the deadline and its breaker
    (_refetch_pass). A record is asked of its own sources first and of OpenAlex only when those
    answered without an abstract for it.

    Identity guard: a returned abstract is adopted only when the returned title is the stored
    paper's (_same_title, the test PubMed repair uses); otherwise the record is left as it is and
    the pair is counted (`mismatch`, the record's next source is still tried) and listed. An adopted
    abstract sets abstract_source to the source it came from, and a bioRxiv/medRxiv answer sets the
    record's license. A record whose source did not answer (refused, rate-limited, failed, out of
    time) is left untouched and counted `unsearched`, and its later sources are not asked: a failed
    request is no evidence that the paper has no abstract. Counts: `filled` (blank before),
    `replaced` (different text before), `confirmed` (same text, now with its source), `not_found`
    (every source answered without a usable abstract).

    `write(records)` is called after each source that adopted an abstract, so a later failure
    keeps the sources already finished."""
    if mode not in REFETCH_MODES:
        raise ValueError(f"refetch mode {mode!r}; use one of {REFETCH_MODES}")
    pace = dict(REFETCH_SLEEP, **(sleeps or {}))
    stats = {"targets": 0, "no_source": 0, "filled": 0, "replaced": 0, "confirmed": 0, "mismatch": 0,
             "not_found": 0, "unsearched": 0}
    by_source = {s: 0 for s in ("arxiv", "pubmed", "biorxiv", "medrxiv", "openalex")}
    plans, targets = {}, []
    for r in records:
        if mode == "empty" and (r.get("abstract") or "").strip():
            continue
        plan = dict(_refetch_plan(r, sources))
        if not plan:
            if any(_ids(r)):
                stats["no_source"] += 1
            continue
        plans[id(r)] = plan
        targets.append(r)
    stats["targets"] = len(targets)
    state = {id(r): "open" for r in targets}
    mismatches = []
    print(f"  {len(targets)} record(s) to re-fetch ({mode}); {stats['no_source']} with identifiers "
          "no enabled source can be asked by")
    for src in REFETCH_ORDER:
        todo = [r for r in targets if state[id(r)] == "open" and src in plans[id(r)]]
        if not todo:
            continue
        keys = list(dict.fromkeys(plans[id(r)][src] for r in todo))
        ask, batch = REFETCH_ASK[src]
        print(f"\n=== Re-fetch: {src} ({len(keys)} identifier(s), batches of {batch}) ===")
        got, unanswered = _refetch_pass(src, keys, ask, batch, pace[src])
        adopted = 0
        for r in todo:
            key = plans[id(r)][src]
            if key in unanswered:
                state[id(r)] = "unsearched"
                continue
            g = got.get(key)
            if g is None or not (g.get("abstract") or "").strip():
                continue                                   # answered without one: next source
            if not _same_title(g.get("title") or "", r.get("title") or ""):
                stats["mismatch"] += 1
                mismatches.append((src, r.get("title") or "", g.get("title") or ""))
                continue
            old, origin = r.get("abstract") or "", g.get("abstract_source") or src
            _set_abstract(r, g["abstract"], origin)
            if g.get("license"):
                _place(r, "license", g["license"], "source")
            stats["filled" if not old.strip() else "confirmed" if old == g["abstract"] else "replaced"] += 1
            by_source[origin] = by_source.get(origin, 0) + 1
            state[id(r)] = "done"
            adopted += 1
        print(f"  {src}: {adopted} abstract(s) adopted, {len(unanswered)} identifier(s) unanswered")
        if adopted and write is not None:
            write(records)
    stats["unsearched"] = sum(1 for v in state.values() if v == "unsearched")
    stats["not_found"] = sum(1 for v in state.values() if v == "open")
    stats.update({f"from_{s}": n for s, n in by_source.items()})
    if mismatches:
        print(f"  {len(mismatches)} answer(s) refused: the returned title is not the stored paper's "
              "(the stored id may be wrong):")
        for src, mine, theirs in mismatches[:50]:
            print(f"    - {src}: stored {mine[:70]!r} / returned {theirs[:70]!r}")
        if len(mismatches) > 50:
            print(f"    ... and {len(mismatches) - 50} more")
    return stats


SOURCES = ("arxiv", "openalex", "s2", "pubmed", "biorxiv")


@dataclass
class Config:
    """Every AI4SCI_* run knob, validated (see read_config)."""
    offline: bool = False
    queries_only: bool = False
    crossref: bool = False
    repair_pubmed: bool = False
    prune_offtopic: bool = False
    refile_rxiv: bool = False
    refetch_abstracts: str = ""                        # '' (off), 'empty' or 'all'
    sources: set = field(default_factory=lambda: set(SOURCES))
    deadline: int = 540
    arxiv_pages: int = 1
    biorxiv_pages: int = 120
    biorxiv_days: int = 45
    pubmed_retmax: int = 50
    presleep: int = 0
    arxiv_sleep: float = 8.0
    openalex_sleep: float = 0.6
    s2_sleep: float = 1.5
    queries_path: str = ""
    extra: list = field(default_factory=list)          # keyword queries of the AI4SCI_QUERIES file
    titles: list = field(default_factory=list)         # its "landmark": true items (exact titles)
    only: list = field(default_factory=list)


def read_config() -> Config:
    """Read and validate every run knob before any work. A value that would silently change what
    runs (AI4SCI_OFFLINE=true read as 'online', an unknown source that runs nothing and still
    rewrites the outputs, a negative pace) stops the run with SystemExit naming the variable."""
    raw_src = os.environ.get("AI4SCI_SOURCE")
    if raw_src is None or raw_src.strip().lower() == "all":
        sources = set(SOURCES)
    else:
        names = [s.strip().lower() for s in raw_src.split(",")]
        bad = sorted({n for n in names if n not in SOURCES})
        if bad or not any(names):
            raise SystemExit(f"AI4SCI_SOURCE={raw_src!r}: unknown or empty source name(s) {bad}; "
                             f"use 'all' or a comma list of {', '.join(SOURCES)}")
        sources = set(names)
    queries_path = _env_raw("AI4SCI_QUERIES")
    try:
        extra = load_extra_queries(queries_path, include_titles=False)
        titles = load_title_queries(queries_path)
    except (OSError, ValueError, AttributeError, TypeError) as e:
        raise SystemExit(f"AI4SCI_QUERIES={queries_path!r}: cannot read the query file ({e})") from e
    raw_refetch = _env_raw("AI4SCI_REFETCH_ABSTRACTS").lower()
    if raw_refetch not in ("",) + REFETCH_MODES:
        raise SystemExit(f"AI4SCI_REFETCH_ABSTRACTS={os.environ.get('AI4SCI_REFETCH_ABSTRACTS')!r}: use "
                         "'empty' (blank abstracts only) or 'all' (every record with an identifier), "
                         "or unset it")
    cfg = Config(
        offline=_env_flag("AI4SCI_OFFLINE"),
        queries_only=_env_flag("AI4SCI_QUERIES_ONLY"),
        crossref=_env_flag("AI4SCI_CROSSREF"),
        repair_pubmed=_env_flag("AI4SCI_REPAIR_PUBMED"),
        prune_offtopic=_env_flag("AI4SCI_PRUNE_OFFTOPIC"),
        refile_rxiv=_env_flag("AI4SCI_REFILE_RXIV"),
        refetch_abstracts=raw_refetch,
        sources=sources,
        deadline=_env_int("AI4SCI_DEADLINE", 540, 1),
        arxiv_pages=_env_int("AI4SCI_ARXIV_PAGES", 1, 1),
        biorxiv_pages=_env_int("AI4SCI_BIORXIV_PAGES", 120, 1),
        biorxiv_days=_env_int("AI4SCI_BIORXIV_DAYS", 45, 1),
        pubmed_retmax=_env_int("AI4SCI_PUBMED_RETMAX", 50, 1),
        presleep=_env_int("AI4SCI_PRESLEEP", 0, 0),
        # arXiv's API terms ask for at least 3 s between requests; the project measured that 5 s
        # tripped its breaker and locked the address out for 78 minutes, and that 8 s ran clean.
        arxiv_sleep=_env_float("AI4SCI_ARXIV_SLEEP", 8.0, 0.0),
        openalex_sleep=_env_float("AI4SCI_OPENALEX_SLEEP", 0.6, 0.0),
        s2_sleep=_env_float("AI4SCI_S2_SLEEP", 1.5, 0.0),
        queries_path=queries_path,
        extra=extra,
        titles=titles,
        only=[p.strip() for p in os.environ.get("AI4SCI_ONLY_CATS", "").split(",") if p.strip()],
    )
    # Unset or '' means no filter; a non-blank value that names no prefix (',' or ' , ') must not
    # silently widen the run to every category.
    if os.environ.get("AI4SCI_ONLY_CATS", "").strip() and not cfg.only:
        raise SystemExit(f"AI4SCI_ONLY_CATS={os.environ.get('AI4SCI_ONLY_CATS')!r}: names no category "
                         "prefix; unset it (or set '') for every category, or give e.g. 12,16")
    if cfg.queries_only and not (cfg.extra or cfg.titles):
        raise SystemExit("AI4SCI_QUERIES_ONLY=1 needs AI4SCI_QUERIES=<file> with at least one query; "
                         "without it the run would use every built-in query")
    if cfg.refetch_abstracts and cfg.offline:
        raise SystemExit("AI4SCI_REFETCH_ABSTRACTS needs the network; it cannot run with AI4SCI_OFFLINE=1")
    if cfg.refetch_abstracts and not (cfg.sources & set(REFETCH_ORDER)):
        raise SystemExit(f"AI4SCI_SOURCE={raw_src!r} names no source abstracts can be re-fetched from "
                         f"({', '.join(REFETCH_ORDER)}; Semantic Scholar is not one)")
    unmatched = [p for p in cfg.only if not any(c.startswith(p) for c in CATEGORIES)]
    if unmatched:
        raise SystemExit(f"AI4SCI_ONLY_CATS={os.environ.get('AI4SCI_ONLY_CATS')!r}: prefix(es) "
                         f"{unmatched} match no category id (ids look like {next(iter(CATEGORIES))})")
    return cfg


# ---------------------------------------------------------------------------
# Running one phase (one source over every query)
# ---------------------------------------------------------------------------
ERROR_BREAKER = 5           # failed queries in a row that end a phase


def _show(cat, query):
    return f"{cat[:24]:24} '{query[:38]}'"


def run_phase(index, name: str, items, search, sleep_s: float, breaker: int = 4):
    """Run `search(query) -> (records, status)` over `items` ([(category, query)]), merging every
    record into `index`. Returns the (category, query) pairs that did not complete.

    'ok' prints '-> N'. 'blocked' (access refused) prints BLOCKED and ends the phase at once.
    'ratelimit' backs off 5 s per consecutive answer and ends the phase after `breaker` in a row.
    'error' prints FAILED, never '-> N', and ends the phase after ERROR_BREAKER in a row. Under 30 s
    of the deadline the phase stops. Every query not run, and every one that did not end 'ok', is
    lost. When the phase was not ended early and time allows, the lost queries are tried once more;
    the ones still lost are printed, one per line, after a count."""
    if not items:
        return []
    print(f"\n=== {name} ===")
    lost, consec_rl, consec_err, stopped = [], 0, 0, False
    for i, (cat, query) in enumerate(items, 1):
        if time_left() < 30:
            print(f"  (deadline guard at {name} {i}/{len(items)})")
            lost += items[i - 1:]
            stopped = True
            break
        recs, status = search(query)
        for r in recs:
            merge(index, r, cat)
        tag = f"  [{i}/{len(items)}] {_show(cat, query)}"
        if status == "ok":
            consec_rl = consec_err = 0
            print(f"{tag} -> {len(recs)}")
            _pause(sleep_s)
            continue
        lost.append((cat, query))
        if status == "blocked":
            print(f"{tag} BLOCKED (access refused), skipping the rest of {name}")
            lost += items[i:]
            stopped = True
            break
        if status == "ratelimit":
            consec_rl, consec_err = consec_rl + 1, 0
            print(f"{tag} RATE-LIMITED ({consec_rl})")
            if consec_rl >= breaker:
                print(f"  warning: {name}: circuit breaker tripped, skipping the rest")
                lost += items[i:]
                stopped = True
                break
            _pause(5 * consec_rl)
        else:
            consec_rl, consec_err = 0, consec_err + 1
            print(f"{tag} FAILED ({status}, {consec_err} in a row)")
            if consec_err >= ERROR_BREAKER:
                print(f"  warning: {name}: {consec_err} failed queries in a row, skipping the rest")
                lost += items[i:]
                stopped = True
                break
            _pause(sleep_s)
    if lost and not stopped and time_left() >= 30:
        print(f"  retrying {len(lost)} query(ies) once")
        for cat, query in list(lost):
            if time_left() < 30:
                break
            recs, status = search(query)
            for r in recs:
                merge(index, r, cat)
            if status == "ok":
                lost.remove((cat, query))
                print(f"  [retry] {_show(cat, query)} -> {len(recs)}")
                _pause(sleep_s)
                continue
            print(f"  [retry] {_show(cat, query)} {status.upper()}")
            if status in ("blocked", "ratelimit"):
                break
            _pause(sleep_s)
    if lost:
        print(f"  {len(lost)} queries not completed in {name}:")
        for cat, query in lost:
            print(f"    - {cat}: {query!r}")
    return lost


TITLE_SEARCHES = (("arxiv", "search_arxiv_title", "arxiv_sleep"),
                  ("openalex", "search_openalex_title", "openalex_sleep"))


def run_title_phase(index, titles, sources, cfg):
    """Look up named papers ([(category, title)]) by exact title and merge what is found under the
    entry's category. Returns counts {'found', 'present', 'not_found', 'unanswered'}.

    A title whose normalised form is already in `index` is 'present' and costs no request.
    Otherwise each of arXiv and OpenAlex in `sources` is asked (search_arxiv_title,
    search_openalex_title, paced by cfg.arxiv_sleep / cfg.openalex_sleep), and only results whose
    title is the same paper's (_same_title) are merged: a loose match is never filed under the
    entry. A title with such a result is 'found'; one every asked source answered 'ok' without one
    is 'not_found'; the rest are 'unanswered'. A source that answers 'blocked', or 'ratelimit'
    three times in a row, is not asked again in this phase; under 30 s of the deadline the phase
    stops and the remaining titles are 'unanswered'."""
    counts = {"found": 0, "present": 0, "not_found": 0, "unanswered": 0}
    live = [(src, fn, pace) for src, fn, pace in TITLE_SEARCHES if src in sources]
    if not titles or not live:
        return counts
    print(f"\n=== Named papers (exact title): {len(titles)} ===")
    streak = {src: 0 for src, _, _ in live}
    for i, (cat, title) in enumerate(titles):
        if "ttl:" + norm_title(title) in index:
            counts["present"] += 1
            continue
        if time_left() < 30 or not live:
            counts["unanswered"] += len(titles) - i
            print(f"  (stopped at {i}/{len(titles)}: "
                  f"{'deadline' if live else 'every source refused or rate-limited'})")
            break
        hits, answered = [], True
        for src, fn, pace in list(live):
            recs, status = globals()[fn](title)
            if status == "ok":
                streak[src] = 0
                hits += [r for r in recs if _same_title(r.get("title") or "", title)]
            else:
                answered = False
                streak[src] = streak[src] + 1 if status == "ratelimit" else streak[src]
                if status == "blocked" or streak[src] >= 3:
                    print(f"  warning: {src}: {status}; no more exact-title lookups there in this run")
                    live.remove((src, fn, pace))
            _pause(getattr(cfg, pace))
        for r in hits:
            merge(index, r, cat)
        if hits:
            counts["found"] += 1
        elif answered:
            counts["not_found"] += 1
            print(f"  not found: {cat}: {title!r}")
        else:
            counts["unanswered"] += 1
    print(f"  named papers: {counts['found']} found, {counts['present']} already present, "
          f"{counts['not_found']} not found, {counts['unanswered']} unanswered "
          "(rate limit, refused, failed or out of time)")
    return counts


def _collect(index, cfg, work, sources, offline, lost_by_phase, titles=()):
    """The network phases of a run (arXiv through bioRxiv/medRxiv), merging into `index` and
    recording (lost queries, number of queries) per phase in `lost_by_phase`."""
    def phase(name, items, search, sleep_s, breaker=4):
        lost_by_phase[name] = (run_phase(index, name, items, search, sleep_s, breaker), len(items))

    arxiv_sleep = cfg.arxiv_sleep                # default 8 s: 5 s locked the address out for 78 min
    if titles and not offline:
        run_title_phase(index, titles, sources, cfg)
    if "arxiv" in sources:
        arxiv_pages = cfg.arxiv_pages
        phase(f"Phase 1a: arXiv (relevance, up to {arxiv_pages} page(s))", work,
              lambda q: search_arxiv_deep(q, arxiv_pages, arxiv_sleep), arxiv_sleep)
        phase("Phase 1b: arXiv (newest first)", work,
              lambda q: search_arxiv(q, max_results=50, recent=True), arxiv_sleep)
    if "openalex" in sources:
        phase("Phase 2: OpenAlex (relevance + 2025+)", work, search_openalex, cfg.openalex_sleep)
        if work:
            print(f"  OpenAlex gate dropped {GATE_DROPPED['openalex']} off-topic results")
    if "s2" in sources:
        phase("Phase 3: Semantic Scholar (relevance + 2025+)", work, search_semantic_scholar,
              cfg.s2_sleep, breaker=6)
    bio_work = [(c, q) for c, q in work if c.startswith(BIOMED_CATS)]
    if "pubmed" in sources:
        phase("Phase 4: PubMed (relevance + last 18 months)", bio_work,
              lambda q: search_pubmed(q, retmax=cfg.pubmed_retmax), 0.4)
    bio_cats = sorted({c for c, _ in bio_work})
    # No biomedical category in this run: nothing to match the preprints to, so make no requests.
    if "biorxiv" in sources and not offline and bio_cats:
        pages = cfg.biorxiv_pages                # pages of the server's size (not checked live)
        days = cfg.biorxiv_days
        for server in ("biorxiv", "medrxiv"):
            if time_left() < 60:
                print(f"  (deadline guard: {server} not walked)")
                break
            print(f"\n=== Phase 5: {server} (last {days} days, keyword-matched) ===")
            n = 0
            for rec, cats in fetch_rxiv_recent(server, days=days, max_pages=pages, cats=bio_cats):
                for c in cats:
                    merge(index, dict(rec), c)
                n += 1
            print(f"  matched {n} recent {server} preprints to {len(bio_cats)} categories")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global DEADLINE_SECONDS, START
    cfg = read_config()
    DEADLINE_SECONDS = cfg.deadline
    CAT_DIR.mkdir(parents=True, exist_ok=True)
    # Maintenance modes: the corpus is read once, repaired, re-fetched, pruned and re-filed in that
    # order, and written once before the offline pass (plus one write right after the networked
    # PubMed repair and one after each re-fetch source that changed something, so their results
    # survive a later failure). The offline pass then starts from these records instead of reading
    # the shards again. The repair comes before the re-fetch because re-fetching by id is only right
    # once the wrong ids are cleared.
    if (cfg.prune_offtopic or cfg.refile_rxiv) and public_marker().exists():
        raise SystemExit(f"{public_marker()}: this corpus is a public copy with its abstracts removed, and "
                         "AI4SCI_PRUNE_OFFTOPIC / AI4SCI_REFILE_RXIV judge records by title and abstract. "
                         "Re-fetch the abstracts first (AI4SCI_REFETCH_ABSTRACTS=all, on its own run), "
                         "then run them.")
    stored = None
    if cfg.repair_pubmed or cfg.refetch_abstracts or cfg.prune_offtopic or cfg.refile_rxiv:
        stored = read_corpus()
        cfg.offline = True                       # then rewrite outputs only (re-dedups on true ids)
    if cfg.repair_pubmed:
        print(f"=== Repairing PubMed ids over {len(stored)} stored papers ===")
        stats = repair_pubmed_ids(stored, START + DEADLINE_SECONDS)
        print("  repair stats: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        if stats["unchecked"] or stats["unsearched"]:
            print(f"  {stats['unchecked']} PMID(s) unchecked and {stats['unsearched']} wrong id(s) "
                  "unsearched (rate limit, failed request or deadline); they are unchanged. Re-run "
                  "AI4SCI_REPAIR_PUBMED=1 with a larger AI4SCI_DEADLINE to finish them.")
        write_corpus(stored)
    if cfg.refetch_abstracts:
        print(f"=== Re-fetching abstracts by identifier over {len(stored)} stored papers "
              f"(AI4SCI_REFETCH_ABSTRACTS={cfg.refetch_abstracts}) ===")
        stats = refetch_abstracts(stored, cfg.refetch_abstracts, cfg.sources,
                                  sleeps={"arxiv": cfg.arxiv_sleep, "openalex": cfg.openalex_sleep},
                                  write=write_corpus)
        print("  re-fetch stats: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        if stats["unsearched"]:
            print(f"  {stats['unsearched']} record(s) unsearched (refused, rate limit, failed request or "
                  "deadline); they are unchanged. Re-run with a larger AI4SCI_DEADLINE to finish them.")
        elif public_marker().exists() and set(REFETCH_ORDER) <= cfg.sources:
            public_marker().unlink()
            print(f"  every source answered for every target: removed {public_marker().name}")
    if cfg.prune_offtopic:
        extra_by_cat = {}
        files = sorted(str(f) for f in OUT.glob("branch-queries*.json"))
        if cfg.queries_path and cfg.queries_path not in files:
            files.append(cfg.queries_path)
        for f in files:
            for cat, q in load_extra_queries(f):
                extra_by_cat.setdefault(cat, []).append(q)
        kept, dropped = prune_off_topic(stored, extra_by_cat)
        print(f"=== Off-topic prune: {len(stored)} stored, dropped {len(dropped)} OpenAlex-only "
              f"records with no AI signal and no query-term match ===")
        stored = kept
    if cfg.refile_rxiv:
        n = refile_rxiv(stored)
        print(f"=== Re-filed {n} bioRxiv/medRxiv records to at most 2 categories each ===")
    if cfg.prune_offtopic or cfg.refile_rxiv:
        write_corpus(stored)
    # Dedup index: 'doi:' / 'arx:' / 'pmid:' / 'ttl:<norm>[#n]' key -> record; one record sits under
    # several keys (see merge for the identity rules).
    index = {}
    seen_record_ids = set()

    seeded = load_existing(index, stored)
    if seeded:
        print(f"Loaded {seeded} papers from previous run (accumulating)")
    n_lm = seed_landmarks(index)
    print(f"Seeded {n_lm} curated landmark papers\n")

    offline = cfg.offline
    sources = cfg.sources                        # AI4SCI_SOURCE=all | comma list of SOURCES
    if offline:
        print("OFFLINE mode: skipping network; rewriting outputs only\n")
    elif cfg.presleep > 0:
        print(f"Pre-sleep {cfg.presleep}s to let API rate limits cool down...")
        time.sleep(cfg.presleep)
        START = time.monotonic()                 # the cool-down does not count against the deadline

    queries = [(cat, q) for cat, meta in CATEGORIES.items() for q in meta["queries"]]
    # AI4SCI_QUERIES=<file.json>: an extra list of {"category": ..., "query": ...} to run on top
    # of the built-in ones (a branching sub-topic taxonomy); AI4SCI_QUERIES_ONLY=1 runs only it.
    # (read_config loaded the file and refuses QUERIES_ONLY without one.)
    # Its "landmark": true items are exact titles of named papers: they run as exact-title lookups
    # (run_title_phase), never as keyword searches.
    extra = cfg.extra
    if extra or cfg.titles:
        if cfg.queries_only:
            queries = []
        queries += extra
        print(f"Extra queries: {len(extra)} keyword queries and {len(cfg.titles)} named-paper titles "
              f"from {cfg.queries_path}")
    # One run per (category, query), however the query is spelled (case, spaces, hyphens).
    seen_q, unique = set(), []
    for cq in queries:
        if _query_key(*cq) not in seen_q:
            seen_q.add(_query_key(*cq))
            unique.append(cq)
    queries = unique
    titles = cfg.titles
    # AI4SCI_ONLY_CATS=14,15 restricts collection to matching category prefixes
    # (lets a follow-up run target only under-filled categories -> fewer requests,
    # less re-throttling). read_config checked that every prefix matches a category.
    only = cfg.only
    if only:
        queries = [(c, q) for c, q in queries if any(c.startswith(p) for p in only)]
        titles = [(c, t) for c, t in titles if any(c.startswith(p) for p in only)]
    # The overview category's queries run first. It was added when 11_overview-position was the
    # least-filled category and tail-end throttling kept starving it; it no longer is (2026-11:
    # 3,177 records, while 20_energy-batteries-sustainability, 33_geoscience-subsurface-solid-earth
    # and 34_scientific-instrumentation-facilities hold about 1,000 or fewer), so to favour an
    # under-filled category now, target it with AI4SCI_ONLY_CATS.
    queries.sort(key=lambda cq: 0 if cq[0] == "11_overview-position" else 1)
    total_q = len(queries)
    if not offline:
        print(f"Collecting across {len(CATEGORIES)} categories, {total_q} queries; sources={sorted(sources)}")
        print(f"Effective config: sources={','.join(sorted(sources))} queries={total_q} "
              f"deadline={cfg.deadline}s pace(arxiv={cfg.arxiv_sleep:g}s openalex={cfg.openalex_sleep:g}s "
              f"s2={cfg.s2_sleep:g}s) arxiv_pages={cfg.arxiv_pages} biorxiv_pages={cfg.biorxiv_pages} "
              f"biorxiv_days={cfg.biorxiv_days} pubmed_retmax={cfg.pubmed_retmax} named_titles={len(titles)}")
    work = [] if offline else queries

    lost_by_phase = {}                           # phase name -> ([(category, query)] lost, queries run)
    failure = None
    try:
        _collect(index, cfg, work, sources, offline, lost_by_phase, titles)
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001 - write what was collected first
        failure = e
        print(f"\n! collection stopped by {type(e).__name__}: {e}")
        print("  skipping the abstract backfill and Crossref; writing what was collected")
    if any(lost for lost, _ in lost_by_phase.values()):
        print("\n=== Queries not completed (blocked, failed, rate-limited or out of time) ===")
        for name, (lost, total) in lost_by_phase.items():
            if lost:
                print(f"  {name}: {len(lost)} of {total}")

    # Collapse shared records to a unique list.
    records = []
    for rec in index.values():
        rid = id(rec)
        if rid in seen_record_ids:
            continue
        seen_record_ids.add(rid)
        rec = dict(rec)
        rec["categories"] = sorted(rec["categories"])
        srcs = sorted(rec.pop("sources", None) or ())
        if len(srcs) > 1:                        # a missing 'sources' means [source]
            rec["sources"] = srcs
        records.append(rec)

    # Sort: by citations desc (None -> -1), then year desc.
    def sort_key(r):
        c = r.get("citations")
        c = c if isinstance(c, int) else -1
        y = r.get("year") or 0
        return (-c, -y)

    records.sort(key=sort_key)

    # ---- Abstract backfill (title-only records are useless to the retriever) ----
    if failure is None and not offline and "s2" in sources and time_left() > 60:
        print("\n=== Abstract backfill (Semantic Scholar batch) ===")
        print(f"  filled {backfill_abstracts(records, START + DEADLINE_SECONDS)} abstracts")

    # ---- Optional: Crossref citation enrichment ----
    if failure is None and not offline and cfg.crossref:
        print("\n=== Crossref citation enrichment ===")
        n = enrich_crossref(records, START + DEADLINE_SECONDS)
        print(f"  enriched {n} papers with citation counts")
        records.sort(key=sort_key)

    write_outputs(records)
    print(f"\nDONE: {len(records)} unique papers across {len(CATEGORIES)} categories.")
    print(f"Output: {OUT}")
    if failure is not None:
        print(f"collection failed ({type(failure).__name__}: {failure}); the outputs hold what was "
              "collected before it", file=sys.stderr)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def authors_str(a, n=6):
    a = a or []
    if len(a) <= n:
        return ", ".join(a)
    return ", ".join(a[:n]) + f", +{len(a) - n} more"


PREPRINT_SOURCES = ("arxiv", "biorxiv", "medrxiv")


def _cites_label(r) -> str:
    """'1,234 citations' for a record with a citation count; else 'preprint' for a preprint (an arXiv,
    bioRxiv or medRxiv record, or an arXiv venue), and 'citations n/a' for anything else: a journal
    article without a count (PubMed's carry none) is not a preprint."""
    c = r.get("citations")
    if isinstance(c, int) and not isinstance(c, bool):
        return f"{c:,} citations"
    if r.get("source") in PREPRINT_SOURCES or str(r.get("venue") or "").startswith("arXiv"):
        return "preprint"
    return "citations n/a"


def _md_text(s) -> str:
    """Text for a markdown heading or bold span: '*', '_' and '`' escaped so a title such as
    'k_B T' or '*-omics' is printed as written instead of turning on emphasis or code."""
    return re.sub(r"([*_`])", r"\\\1", str(s or ""))


CATEGORY_SCOPE_LABEL = "Scope:"        # first word of a reading list's category description line
LANDMARK_MARK = "(landmark)"           # appended to the heading of a curated landmark paper


def write_outputs(records, out=None, abstracts=True, collections=True):
    """Write every generated output: the shards, categories.json, papers.csv, categories/*.md and
    README.md, into OUT (its reading lists into CAT_DIR) or, when `out` is given, into that directory
    and its categories/ subdirectory (created if missing). abstracts=False is the public copy's form
    (tools/export_public_corpus.py): the reading lists carry no quoted abstract excerpt and the README
    no abstract count. collections=False leaves the author collections out of the README (a copy
    written without collections/). The records are written as given; blanking their abstracts is the
    caller's."""
    # JSON (sharded); called with one argument by default, as before
    if out is None:
        write_corpus(records)
        base, cat_dir = OUT, CAT_DIR
    else:
        base = Path(out)
        cat_dir = base / "categories"
        cat_dir.mkdir(parents=True, exist_ok=True)
        write_corpus(records, out=base)
    # Category titles for consumers that only see ids (the web UI's Library screen).
    (base / "categories.json").write_text(
        json.dumps({c: {"title": m["title"], "why": m["why"]} for c, m in CATEGORIES.items()},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    # CSV
    with (base / "papers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["title", "year", "citations", "venue", "categories", "url", "doi", "arxiv_id", "authors"]
        )
        for r in records:
            w.writerow(
                [
                    r["title"],
                    r.get("year") or "",
                    r.get("citations") if isinstance(r.get("citations"), int) else "",
                    r.get("venue", ""),
                    ";".join(r.get("categories", [])),
                    r.get("url", ""),
                    r.get("doi", ""),
                    r.get("arxiv_id", ""),
                    "; ".join(r.get("authors") or []),
                ]
            )

    # Per-category markdown
    by_cat = {c: [] for c in CATEGORIES}
    for r in records:
        for c in r.get("categories", []):
            if c in by_cat:
                by_cat[c].append(r)

    for cat, meta in CATEGORIES.items():
        rows = sorted(
            by_cat[cat],
            key=lambda r: (
                0 if r.get("landmark") else 1,
                -(r["citations"] if isinstance(r.get("citations"), int) else -1),
                -(r.get("year") or 0),
            ),
        )
        n_lm = sum(1 for r in rows if r.get("landmark"))
        # The scope line is plain text: every line starting with '> ' is an abstract excerpt, which
        # is what tools/export_public_corpus.py checks a public copy for.
        lines = [
            f"# {meta['title']}",
            "",
            f"{CATEGORY_SCOPE_LABEL} {meta['why']}",
            "",
            f"{len(rows):,} paper{'' if len(rows) == 1 else 's'}, sorted "
            + (f"with the {n_lm} curated landmark{'' if n_lm == 1 else 's'} (marked `{LANDMARK_MARK}`) "
               "first, then " if n_lm else "")
            + "by citation count, then by year, newest first.",
            "",
        ]
        for i, r in enumerate(rows, 1):
            mark = f" {LANDMARK_MARK}" if r.get("landmark") else ""
            lines.append(f"### {i}. {_md_text(r['title'])}{mark}")
            authors = _md_text(authors_str(r.get("authors")))
            meta_parts = ([f"*{authors}*"] if authors else []) + [
                str(r.get("year") or "n.d."), *([str(r["venue"])] if r.get("venue") else []),
                _cites_label(r)]
            lines.append(", ".join(meta_parts))
            # The record's url is printed only when it is not the DOI or arXiv link printed beside it.
            ids = []
            if r.get("doi"):
                ids.append(("doi", f"https://doi.org/{r['doi']}"))
            if r.get("arxiv_id"):
                ids.append(("arxiv", f"https://arxiv.org/abs/{r['arxiv_id']}"))
            url = r.get("url") or ""
            same = url.rstrip("/").lower() in {u.lower() for _, u in ids}
            links = ([f"[link]({url})"] if url and not same else []) + [f"[{k}]({u})" for k, u in ids]
            if links:
                lines.append(", ".join(links))
            abs_ = (r.get("abstract") or "") if abstracts else ""
            if abs_:
                lines.append("")
                lines.append("> " + (abs_[:600] + ("…" if len(abs_) > 600 else "")))
            lines.append("")
        (cat_dir / f"{cat}.md").write_text("\n".join(lines), encoding="utf-8")

    if out is None and abstracts:
        write_readme(records, by_cat)
    else:
        write_readme(records, by_cat, out=base, abstracts=abstracts, collections=collections)


DATA_NOTICE = "DATA-NOTICE.md"       # license of the compilation and source credits, beside the README

# Group of each category in the README table: which part of a research workflow its papers cover.
CATEGORY_GROUPS = {
    "01_autonomous-ai-scientists": "End-to-end systems",
    "02_hypothesis-generation": "Hypothesis generation",
    "03_experiment-design-automation": "Experiment and simulation",
    "04_simulation-testing-environments": "Experiment and simulation",
    "05_scientific-discovery-ml": "Analysis of results",
    "06_foundation-models-for-science": "Models and infrastructure",
    "07_llm-reasoning-agents": "Models and infrastructure",
    "08_domain-applications": "Application domain",
    "09_evaluation-benchmarks": "Evaluation",
    "10_data-knowledge-infra": "Models and infrastructure",
    "11_overview-position": "Surveys and context",
    "12_biology-genomics": "Application domain",
    "13_chemistry-materials": "Application domain",
    "14_physics-astronomy": "Application domain",
    "15_earth-climate": "Application domain",
    "16_health-neuroscience": "Application domain",
    "17_math-cs-theory": "Application domain",
    "18_ml-methods-for-science": "Models and infrastructure",
    "19_quantum-computing-physics": "Application domain",
    "20_energy-batteries-sustainability": "Application domain",
    "21_cryptography-security-ml": "Application domain",
    "35_post-quantum-cryptography": "Application domain",
    "22_immunology-infectious-disease": "Application domain",
    "23_robotics-embodied-automation": "Experiment and simulation",
    "24_protein-design-structural-biology": "Application domain",
    "25_epidemiology-public-health": "Application domain",
    "26_agriculture-ecology-environment": "Application domain",
    "27_pharmacology-admet-drug-development": "Application domain",
    "28_social-science-economics-behavior": "Application domain",
    "29_scientific-computing-hpc-software": "Models and infrastructure",
    "30_research-integrity-governance": "Surveys and context",
    "31_engineering-design-eda": "Application domain",
    "32_synthetic-biology-metabolic-engineering": "Application domain",
    "33_geoscience-subsurface-solid-earth": "Application domain",
    "34_scientific-instrumentation-facilities": "Experiment and simulation",
}


def write_readme(records, by_cat, out=None, abstracts=True, collections=True):
    """README.md of the corpus directory (OUT unless `out` is given). abstracts=False writes the
    public copy's README: no abstract count, and a section saying the abstracts are withheld and how
    to restore them."""
    n = len(records)
    by_src = {}
    for r in records:
        by_src[r.get("source", "?")] = by_src.get(r.get("source", "?"), 0) + 1
    src_str = ", ".join(f"{c:,} {s}" for s, c in sorted(by_src.items(), key=lambda kv: -kv[1]))
    n_abs = sum(1 for r in records if (r.get("abstract") or "").strip())
    n_recent = sum(1 for r in records if (r.get("year") or 0) >= 2025)
    n_long = sum(1 for r in records if len(r.get("authors") or []) > 12)
    top = sorted(
        records,
        key=lambda r: -(r["citations"] if isinstance(r.get("citations"), int) else -1),
    )[:15]

    lines = [
        "# AI-for-science paper corpus",
        "",
        "Bibliographic records of papers on AI and machine learning applied to scientific research, "
        f"filed under {len(CATEGORIES)} topic categories (a paper can be filed under more than one). "
        "The platform in `phase0/` indexes these records for question answering with citations and "
        "for its evaluation scripts. The files are generated by `collect_papers.py` at the repository "
        "root; edit the collector, not the files.",
        "",
        f"- {n:,} unique papers, deduplicated by DOI, arXiv id, PMID and title. By the `source` field "
        f"(the first source that returned the record): {src_str}.",
        (f"- {n_abs:,} records have an abstract; {n_recent:,} papers are dated 2025 or later." if abstracts
         else f"- Abstracts are not included in this copy (see below); {n_recent:,} papers are dated "
              "2025 or later."),
        "",
        "The records come from open APIs that need no key: the "
        "[arXiv API](https://info.arxiv.org/help/api/index.html), "
        "[OpenAlex](https://docs.openalex.org/), "
        "[PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) and "
        "[bioRxiv/medRxiv](https://api.biorxiv.org/) for search, "
        "[Semantic Scholar](https://api.semanticscholar.org/) as a best-effort source for search and "
        "abstract backfill (its keyless shared pool is often rate-limited), and "
        "[Crossref](https://api.crossref.org/) for optional citation counts (`AI4SCI_CROSSREF=1`). "
        f"[{DATA_NOTICE}]({DATA_NOTICE}) gives the license and the source credits; the compilation "
        "(selection, categories, landmark list) is dedicated to the public domain under CC0 1.0.",
        "",
        "To regenerate these files from the stored records without any network request, run this "
        "from the repository root:",
        "",
        "```",
        "AI4SCI_OFFLINE=1 python3 -u collect_papers.py",
        "```",
        "",
        "Without `AI4SCI_OFFLINE=1` the same command starts a networked collection that adds to the "
        "corpus.",
        "",
        *([] if abstracts else _withheld_section(collections)),
        "## Files",
        "",
        "- `papers-0001.json`, `papers-0002.json`, ...: the records, as JSON lists of up to 10,000 per "
        "file (GitHub refuses files over 100 MB).",
        "- `papers.csv`: one row per paper with title, year, citations, venue, categories, url, doi, "
        "arxiv_id and authors (no abstracts).",
        "- `categories.json`: category id to title and scope.",
        "- `categories/*.md`: one reading list per category. A paper without a citation count is "
        "marked `preprint` when it is one, else `citations n/a`.",
        f"- `{DATA_NOTICE}`: the license of the compilation, source credits, and why and how "
        "abstracts are handled.",
        "- `branch-queries*.json`: extra query lists for `AI4SCI_QUERIES`.",
        *(["- `collections/`: author collections kept beside the corpus and not merged into it (see "
           "`collections/README.md`)."] if collections else []),
        "",
        "Read the shards in name order as one list. The platform's loader does this when "
        "`AISCI_CORPUS` names `papers.json`; the default is `papers/papers.json` in this repository. "
        "From `phase0/`, set `AISCI_CORPUS=../papers/papers.json` (a relative value is resolved "
        "against the current directory).",
        "",
        "## Record fields",
        "",
        "Every record has `title`, `authors` (the collector's parsers keep at most 12 names"
        + (f"; {n_long:,} record{' lists' if n_long == 1 else 's list'} more" if n_long else "")
        + "), `year`, `abstract`, `venue`, `url`, "
        "`doi`, `arxiv_id`, `citations` (an integer, or null when no source gave a count; counts are "
        "a snapshot from OpenAlex, Semantic Scholar or Crossref at collection time), `source`, "
        "`landmark` (true for the curated landmark papers) and `categories` (a list of category ids). "
        "Some records also have `pmid`, `sources` (every source that returned the record, when there "
        "was more than one), `abstract_source` (the source the abstract was fetched from: arxiv, "
        "openalex, s2, pubmed, biorxiv or medrxiv; records collected before this field existed do "
        "not have it) and `license` (bioRxiv and medRxiv records: the preprint's license as the API "
        "reports it, for example `cc_by` or `cc_no`). Other keys are kept as they are.",
        "",
        "## Categories",
        "",
        "The group column says which part of a research workflow a category's papers cover.",
        "",
        "| Group | Category | Papers |",
        "|---|---|---|",
    ]
    for cat, meta in CATEGORIES.items():
        # A category added later without a group is marked as such, never left as an empty cell.
        lines.append(
            f"| {CATEGORY_GROUPS.get(cat, 'Unassigned')} | [{meta['title']}](categories/{cat}.md) | "
            f"{len(by_cat[cat]):,} |"
        )

    lines += ["", "## Most-cited papers in the corpus", ""]
    for r in top:
        c = r.get("citations")
        c = f"{c:,} citations" if isinstance(c, int) else "citations n/a"
        url = r.get("url") or ""
        lines.append(f"- {_md_text(r['title'])} ({r.get('year') or 'n.d.'}, {c})"
                     + (f": <{url}>" if url else ""))
    lines.append("")
    (_corpus_dir(out) / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _withheld_section(collections=True):
    """README lines of a public copy (write_readme with abstracts=False)."""
    return [
        "## Abstracts withheld",
        "",
        "This is the public copy of the corpus. Every record's `abstract` is an empty string"
        + (", here and in `collections/*.json`," if collections else ",")
        + f" and the reading lists quote no abstract; `{PUBLIC_MARKER}` "
        "records how many were removed. All other fields are kept. The identifiers (`arxiv_id`, "
        "`pmid`, `doi`) say where each abstract can be fetched again. Retrieval over this copy works "
        "on titles and the other metadata only; the platform's published evaluation numbers were "
        f"measured with abstracts present. [{DATA_NOTICE}]({DATA_NOTICE}) explains why abstracts are "
        "left out.",
        "",
        "To restore them, put these files where the collector keeps its corpus (`papers/` next to "
        "`collect_papers.py`) and run `AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py` on a "
        "machine with network access to the paper APIs. It re-fetches each abstract by stored "
        "identifier (arXiv id, PMID, bioRxiv/medRxiv DOI, then DOI on OpenAlex), adopts it only when "
        "the returned title matches the stored one, records `abstract_source`, and removes the marker "
        "once every source has answered for every record. The run stops at `AI4SCI_DEADLINE` (540 s "
        "by default), which is not enough for the whole corpus at the default pacing; raise it, or "
        "re-run with `AI4SCI_REFETCH_ABSTRACTS=empty` to ask only for abstracts still missing. While "
        f"`{PUBLIC_MARKER}` is present, `AI4SCI_PRUNE_OFFTOPIC` and `AI4SCI_REFILE_RXIV` refuse to "
        "run, because they judge records by title and abstract.",
        "",
        "Derived caches built from the private corpus (the platform's embedding and chunk caches in "
        "its data directory, `.aiscience/` unless `AISCI_DATA_DIR` says otherwise) also hold abstract "
        "text; they are not part of this copy.",
        "",
    ]


if __name__ == "__main__":
    main()
