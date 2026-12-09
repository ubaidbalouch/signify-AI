/** Common English words used to suggest corrections for fingerspelled words. */
const COMMON_WORDS = `
the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she or an will my one all would there their what so up out if about who get which go me when make can like time no just him know take people into year your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because any these give day most us is are was were been has had did said each tell very where much before right too mean old same boy follow came want show also around form three small set put end does another large must big even such because turn here why ask went men read need land different home move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eyes light thought head under story saw left don't few while along might close something seem next hard open example begin life always those both paper together got group often run important until children side feet car mile night walk white sea began grow took river four carry state once book hear stop without second later miss idea enough eat face watch far indian real almost let above girl sometimes mountain cut young talk soon list song being leave family hello hi help please thank thanks sorry yes name love friend water eat drink more sign deaf learn school teacher student doctor hospital morning evening today tomorrow yesterday happy sad angry tired hungry sick fine welcome goodbye bye where who what when why how
`
  .split(/\s+/)
  .filter((w) => w.length > 1 || w === "a" || w === "i")
  .map((w) => w.replace(/'/g, "").toUpperCase());

export const WORDS: string[] = Array.from(new Set(COMMON_WORDS));

/** Damerau-Levenshtein distance. */
export function editDistance(a: string, b: string): number {
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      dp[i][j] = Math.min(
        dp[i - 1][j] + 1,
        dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)
      );
      // Adjacent swaps (THNAK -> THANK) count as one edit.
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        dp[i][j] = Math.min(dp[i][j], dp[i - 2][j - 2] + 1);
      }
    }
  }
  return dp[a.length][b.length];
}

/** The word being typed at the end of the sentence ("" after a space). */
export function currentWord(sentence: string): string {
  const m = sentence.match(/([A-Za-z]+)$/);
  return m ? m[1].toUpperCase() : "";
}

/**
 * Up to `max` suggestions for the word being spelled: completions first, then close
 * corrections (one edit for 3-4 letter words, two for longer ones).
 */
export function suggest(word: string, max = 3, words: string[] = WORDS): string[] {
  const w = word.toUpperCase();
  if (w.length < 2) return [];
  const out: string[] = [];
  const add = (c: string) => {
    if (c !== w && !out.includes(c)) out.push(c);
  };
  for (const c of words) if (c.startsWith(w)) add(c);
  const allowed = w.length >= 5 ? 2 : 1;
  const fuzzy = words
    .map((c) => ({ c, d: editDistance(w, c) }))
    .filter(({ c, d }) => d <= allowed && Math.abs(c.length - w.length) <= allowed)
    .sort((x, y) => x.d - y.d);
  for (const { c } of fuzzy) add(c);
  return out.slice(0, max);
}

/** Replace the trailing word of `sentence` with `replacement` plus a space. */
export function applySuggestion(sentence: string, replacement: string): string {
  return sentence.replace(/[A-Za-z]+$/, "") + replacement + " ";
}
