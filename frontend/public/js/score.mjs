// BWF 21-point Match Scoring Manager with manual override, undo, auto-rally sync & persistence
export function createScoreManager(matchId = "default") {
  const STORAGE_KEY = `courtvision_score_${matchId}`;

  const state = {
    teamA: 0,
    teamB: 0,
    setA: 0,
    setB: 0,
    currentSet: 1,
    serving: "A",
    manualOverride: false,
    history: [],
  };

  function isGameWon(a, b) {
    if (a >= 30 || b >= 30) return a !== b;
    if (a >= 21 || b >= 21) return Math.abs(a - b) >= 2;
    return false;
  }

  function save() {
    try {
      if (typeof localStorage !== "undefined") {
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({
            teamA: state.teamA,
            teamB: state.teamB,
            setA: state.setA,
            setB: state.setB,
            currentSet: state.currentSet,
            serving: state.serving,
            manualOverride: state.manualOverride,
          })
        );
      }
    } catch {}
  }

  function load() {
    try {
      if (typeof localStorage !== "undefined") {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const saved = JSON.parse(raw);
          Object.assign(state, saved);
          return true;
        }
      }
    } catch {}
    return false;
  }

  return {
    state,
    load,
    save,
    addPoint(team, frameIdx = 0, timeSec = 0) {
      state.manualOverride = true;
      const snapshot = {
        prevA: state.teamA,
        prevB: state.teamB,
        prevSetA: state.setA,
        prevSetB: state.setB,
        prevCurrentSet: state.currentSet,
        prevServing: state.serving,
        team,
        frameIdx,
        timeSec,
      };

      if (team === "A") state.teamA += 1;
      else if (team === "B") state.teamB += 1;
      state.serving = team;

      const won = isGameWon(state.teamA, state.teamB);
      snapshot.setWon = won;
      if (won) {
        if (state.teamA > state.teamB) state.setA += 1;
        else state.setB += 1;
        state.currentSet += 1;
        state.setWon = true;
      }

      snapshot.scoreA = state.teamA;
      snapshot.scoreB = state.teamB;
      state.history.push(snapshot);
      save();
      return state;
    },
    undo() {
      const last = state.history.pop();
      if (!last) return state;
      state.teamA = last.prevA;
      state.teamB = last.prevB;
      state.setA = last.prevSetA;
      state.setB = last.prevSetB;
      state.currentSet = last.prevCurrentSet;
      state.serving = last.prevServing;
      state.setWon = false;
      save();
      return state;
    },
    reset() {
      state.teamA = 0;
      state.teamB = 0;
      state.setA = 0;
      state.setB = 0;
      state.currentSet = 1;
      state.serving = "A";
      state.manualOverride = false;
      state.setWon = false;
      state.history = [];
      save();
      return state;
    },
    enableAutoSync() {
      state.manualOverride = false;
      save();
      return state;
    },
    syncFromRallies(rallies, currentFrame) {
      if (state.manualOverride || !Array.isArray(rallies)) return state;
      const completed = rallies.filter((r) => r.winner_team && currentFrame >= r.end_frame);
      let autoA = 0;
      let autoB = 0;
      let lastWinner = "A";

      for (const r of completed) {
        if (Array.isArray(r.score_after) && r.score_after.length === 2) {
          autoA = r.score_after[0];
          autoB = r.score_after[1];
        } else if (r.winner_team === "A") {
          autoA += 1;
        } else if (r.winner_team === "B") {
          autoB += 1;
        }
        lastWinner = r.winner_team || lastWinner;
      }

      state.teamA = autoA;
      state.teamB = autoB;
      state.serving = lastWinner;
      return state;
    },
  };
}

