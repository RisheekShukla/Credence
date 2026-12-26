// Two builds of the same frontend.
//   default            talks to the Credence service on this machine (dev-server proxy); live actions work.
//   `--mode showcase`  static hosting with no backend: every step shows a response recorded from the real
//                      service (scripts/record_showcase.py), labelled as recorded; live actions are not offered.
export const SHOWCASE: boolean = import.meta.env.MODE === "showcase";

export const REPO_URL = "https://github.com/RisheekShukla/Credence";
export const AUTHOR = "Risheek Shukla";
