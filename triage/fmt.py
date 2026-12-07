"""Prompt construction. Two tasks on the same features.

binary  keep / reject
band    none / low / medium / high  (particle yield)

Scoring reads the first token of each label, so the labels only need distinct
first tokens, not single-token encodings.
"""
import pandas as pd

BANDS = ["none", "low", "medium", "high"]

SYSTEM_BINARY = (
    "You are a cryo-EM facility scientist triaging motion-corrected micrographs. "
    "Given per-micrograph CTF and motion statistics and the session medians, decide whether "
    "the micrograph is likely to contribute particles to the final 3D reconstruction. "
    "Answer with one word: keep or reject.")

SYSTEM_BAND = (
    "You are a cryo-EM facility scientist triaging motion-corrected micrographs. "
    "Given per-micrograph CTF and motion statistics and the session medians, estimate how many "
    "particles this micrograph will contribute to the final 3D reconstruction. "
    "Answer with one word: none (0), low (1-25), medium (26-100) or high (over 100).")

F = ["rlnCtfMaxResolution", "rlnCtfFigureOfMerit", "rlnCtfAstigmatism", "rlnDefocusU",
     "rlnAccumMotionTotal", "rlnAccumMotionEarly", "rlnAccumMotionLate"]

# Motion carries nothing on this dataset: motion-only trees score AUC 0.508,
# and dropping the three motion features lifts tree balanced accuracy from
# 0.617 to 0.643. "ctf" omits them from the prompt to test the same thing
# for the language model.
FEATURE_SETS = {"all": F, "ctf": F[:4]}


def session_medians(df):
    return df[F].median()


def user_msg(r, med, features="all"):
    head = (
        "Micrograph stats (session median in brackets):\n"
        f"- CTF max resolution: {r.rlnCtfMaxResolution:.2f} A [{med.rlnCtfMaxResolution:.2f}]\n"
        f"- CTF figure of merit: {r.rlnCtfFigureOfMerit:.3f} [{med.rlnCtfFigureOfMerit:.3f}]\n"
        f"- Astigmatism: {r.rlnCtfAstigmatism:.0f} A [{med.rlnCtfAstigmatism:.0f}]\n"
        f"- Defocus: {r.rlnDefocusU/10000:.2f} um [{med.rlnDefocusU/10000:.2f}]\n")
    if features == "all":
        head += (
            f"- Total motion: {r.rlnAccumMotionTotal:.1f} A [{med.rlnAccumMotionTotal:.1f}]\n"
            f"- Early motion: {r.rlnAccumMotionEarly:.1f} A [{med.rlnAccumMotionEarly:.1f}]\n"
            f"- Late motion: {r.rlnAccumMotionLate:.1f} A [{med.rlnAccumMotionLate:.1f}]\n")
    return head


def answer(r, task):
    if task == "band":
        return BANDS[int(r.band_idx)]
    return "keep" if r.keep == 1 else "reject"


def messages(r, med, with_answer=False, task="band", features="all"):
    q = "How many particles?" if task == "band" else "Keep or reject?"
    system = SYSTEM_BAND if task == "band" else SYSTEM_BINARY
    m = [{"role": "system", "content": system},
         {"role": "user", "content": user_msg(r, med, features) + q}]
    if with_answer:
        m.append({"role": "assistant", "content": answer(r, task)})
    return m
