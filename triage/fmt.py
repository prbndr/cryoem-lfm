import pandas as pd

SYSTEM = ("You are a cryo-EM facility scientist triaging motion-corrected micrographs. "
          "Given per-micrograph CTF and motion statistics and the session medians, decide whether "
          "the micrograph is likely to contribute particles to the final 3D reconstruction. "
          "Answer with one word: keep or reject.")

F = ["rlnCtfMaxResolution", "rlnCtfFigureOfMerit", "rlnCtfAstigmatism", "rlnDefocusU",
     "rlnAccumMotionTotal", "rlnAccumMotionEarly", "rlnAccumMotionLate"]


def session_medians(df):
    return df[F].median()


def user_msg(r, med):
    return (
        "Micrograph stats (session median in brackets):\n"
        f"- CTF max resolution: {r.rlnCtfMaxResolution:.2f} A [{med.rlnCtfMaxResolution:.2f}]\n"
        f"- CTF figure of merit: {r.rlnCtfFigureOfMerit:.3f} [{med.rlnCtfFigureOfMerit:.3f}]\n"
        f"- Astigmatism: {r.rlnCtfAstigmatism:.0f} A [{med.rlnCtfAstigmatism:.0f}]\n"
        f"- Defocus: {r.rlnDefocusU/10000:.2f} um [{med.rlnDefocusU/10000:.2f}]\n"
        f"- Total motion: {r.rlnAccumMotionTotal:.1f} A [{med.rlnAccumMotionTotal:.1f}]\n"
        f"- Early motion: {r.rlnAccumMotionEarly:.1f} A [{med.rlnAccumMotionEarly:.1f}]\n"
        f"- Late motion: {r.rlnAccumMotionLate:.1f} A [{med.rlnAccumMotionLate:.1f}]\n"
        "Keep or reject?")


def messages(r, med, with_answer=False):
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(r, med)}]
    if with_answer:
        m.append({"role": "assistant", "content": "keep" if r.keep == 1 else "reject"})
    return m
