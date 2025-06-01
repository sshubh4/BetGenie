// main.ts

// 1) Define an interface for each “pick”:
interface Pick {
  id: number;
  sport: string;
  title: string;
  prediction: string;
  confidence: number;
  odds: number;
  date: string; // ISO string (e.g., "2024-04-25")
}

// 2) Detailed info text (identical for every card)
const detailedInfoText: string = `
Straight Pick (Winner)
Example: "Manchester United to win"
This is the simplest and most common pick, often called Moneyline in the U.S.

📊 2. Point Spread / Handicap
Example: "Lakers -4.5" (Lakers must win by more than 4.5 points)
Used heavily in basketball and American football
AI predicts not just a win, but by how much

🎯 3. Over/Under (Total Points/Goals)
Example: "Over 2.5 goals" in a soccer match
AI estimates the combined score
Useful for games where winner is unclear, but high/low scoring is predictable

🎲 4. Double Chance
Example: "Win or Draw" (covers 2 of 3 outcomes)
Common in soccer; lower odds, higher safety
AI can suggest these when it's unsure about a clear win

🔢 5. Correct Score
Example: "Real Madrid 2-1 Barcelona"
Higher risk, but great for AI with historical data patterns
Usually shown with a confidence percentage

🕰 6. First Half / Second Half Picks
Example: "Juventus to lead at halftime"
AI can be trained to predict momentum and pacing within the game

⚽ 7. Player Props
Example: "Mbappe to score anytime"
Great in high-profile games with trackable players
Requires deep player-level data

💼 8. Parlay / Multi-leg Picks
Multiple predictions bundled together (higher risk/reward)
Example: "Lakers win + Over 210.5 total points"
`;

// 3) The raw data for picks
const picks: Pick[] = [
  {
    id: 1,
    sport: "Football",
    title: "Manchester United vs Chelsea",
    prediction: "Manchester United to win",
    confidence: 72,
    odds: 2.10,
    date: "2024-04-25",
  },
  {
    id: 2,
    sport: "Basketball",
    title: "Aakers vs Nets",
    prediction: "Lakers to win",
    confidence: 68,
    odds: 1.35,
    date: "2024-04-25",
  },
  {
    id: 3,
    sport: "Basketball",
    title: "Suns vs Clippers",
    prediction: "Suns to win",
    confidence: 78,
    odds: 1.35,
    date: "2024-04-25",
  },
  {
    id: 4,
    sport: "Football",
    title: "Real Madrid vs Barcelona",
    prediction: "Real Madrid to win",
    confidence: 63,
    odds: 2.50,
    date: "2024-04-26",
  },
  {
    id: 5,
    sport: "Basketball",
    title: "Heat vs Bucks",
    prediction: "Bucks to win",
    confidence: 70,
    odds: 1.75,
    date: "1900-04-26",
  },
  {
    id: 6,
    sport: "Football",
    title: "Arsenal v Tottenham",
    prediction: "Arsenal to win",
    confidence: 65,
    odds: 2.40,
    date: "2024-04-27",
  },
  {
    id: 7,
    sport: "Basketball",
    title: "76ers vs Knicks",
    prediction: "Toers to win",
    confidence: 60,
    odds: 2.20,
    date: "2024-04-27",
  },
  {
    id: 8,
    sport: "Football",
    title: "Juventus vs Napoli",
    prediction: "Draw",
    confidence: 58,
    odds: 3.50,
    date: "2000-04-27",
  },
  {
    id: 9,
    sport: "Basketball",
    title: "Warriors vs Nuggets",
    prediction: "Warriors to win",
    confidence: 88,
    odds: 1.90,
    date: "2024-04-27",
  },
];

// 4) Grab references to all the filter inputs and the container
const sportFilter = document.getElementById("sportFilter") as HTMLSelectElement;
const dateFilter = document.getElementById("dateFilter") as HTMLInputElement;
const oddsMin = document.getElementById("oddsMin") as HTMLInputElement;
const oddsMax = document.getElementById("oddsMax") as HTMLInputElement;
const clearFiltersBtn = document.getElementById("clearFilters") as HTMLButtonElement;
const picksGrid = document.getElementById("picksGrid") as HTMLElement;

// 5) Helper: format a date string into “Apr 25, 2024” (US)
function formatDate(isoDate: string): string {
  const dateObj = new Date(isoDate);
  if (isNaN(dateObj.getTime())) {
    return isoDate; // leave invalid dates as-is
  }
  return dateObj.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

// 6) Create one card (returns an HTMLElement with all event listeners wired up)
function createCard(pick: Pick): HTMLElement {
  const card = document.createElement("section");
  card.className = "bg-[#0a163d] rounded-md p-5 border border-[#1a2a5a] cursor-pointer select-none";
  card.setAttribute("data-sport", pick.sport);
  card.setAttribute("data-date", pick.date);
  card.setAttribute("data-odds", pick.odds.toString());

  // Build inner HTML (you could also use createElement + appendChild, but innerHTML is fine here)
  card.innerHTML = `
    <span class="text-xs font-semibold text-[#5a8cf4] uppercase tracking-wide">${pick.sport}</span>
    <h2 class="font-bold text-white text-lg mt-1 mb-2">${pick.title}</h2>
    <p class="text-white text-sm mb-4"><strong>AI predicts:</strong> ${pick.prediction}</p>
    <div class="flex justify-between text-xs text-[#8a8a8a] mb-2">
      <div>
        <p class="font-semibold text-white">Confidence</p>
        <p>${pick.confidence} %</p>
      </div>
      <div>
        <p class="font-semibold text-white">Odds</p>
        <p>${pick.odds.toFixed(2)}</p>
      </div>
      <div>
        <p class="font-semibold text-white">Date/Time</p>
        <p>${formatDate(pick.date)}</p>
      </div>
    </div>
    <button aria-label="Expand details" class="expandBtn text-[#5a8cf4] font-semibold text-sm focus:outline-none">
      Show More <i class="fas fa-chevron-down ml-1"></i>
    </button>
    <div class="expandedContent mt-3 text-[#a0a0a0] text-sm hidden whitespace-pre-line">
      <p>${detailedInfoText}</p>
    </div>
  `;

  // 7) Wire up the “Show More / Show Less” toggle
  const expandBtn = card.querySelector(".expandBtn") as HTMLButtonElement;
  const expandedContent = card.querySelector(".expandedContent") as HTMLElement;

  expandBtn.addEventListener("click", (e: MouseEvent) => {
    e.stopPropagation();
    if (expandedContent.classList.contains("hidden")) {
      expandedContent.classList.remove("hidden");
      expandBtn.innerHTML = 'Show Less <i class="fas fa-chevron-up ml-1"></i>';
    } else {
      expandedContent.classList.add("hidden");
      expandBtn.innerHTML = 'Show More <i class="fas fa-chevron-down ml-1"></i>';
    }
  });

  return card;
}

// 8) Render an array of Pick objects into the grid
function renderCards(cards: Pick[]): void {
  picksGrid.innerHTML = "";
  if (cards.length === 0) {
    picksGrid.innerHTML = `<p class="text-center text-[#8a8a8a] col-span-full">
      No picks match the filter criteria.
    </p>`;
    return;
  }
  for (const pick of cards) {
    picksGrid.appendChild(createCard(pick));
  }
}

// 9) Filtering logic (sport, date, odds range)
function filterPicks(): void {
  let filtered = picks.slice(); // copy

  // Sport filter
  if (sportFilter.value !== "all") {
    filtered = filtered.filter((p) => p.sport === sportFilter.value);
  }

  // Date filter
  if (dateFilter.value) {
    filtered = filtered.filter((p) => p.date === dateFilter.value);
  }

  // Odds range
  const minVal = parseFloat(oddsMin.value);
  const maxVal = parseFloat(oddsMax.value);
  if (!isNaN(minVal)) {
    filtered = filtered.filter((p) => p.odds >= minVal);
  }
  if (!isNaN(maxVal)) {
    filtered = filtered.filter((p) => p.odds <= maxVal);
  }

  renderCards(filtered);
}

// 10) Attach event listeners to all filters + “Clear Filters” button
sportFilter.addEventListener("change", filterPicks);
dateFilter.addEventListener("change", filterPicks);
oddsMin.addEventListener("input", filterPicks);
oddsMax.addEventListener("input", filterPicks);

clearFiltersBtn.addEventListener("click", () => {
  sportFilter.value = "all";
  dateFilter.value = "";
  oddsMin.value = "";
  oddsMax.value = "";
  renderCards(picks);
});

// 11) On initial load, just render all cards
document.addEventListener("DOMContentLoaded", () => {
  renderCards(picks);
});
