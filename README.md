# BetGenie

AI-powered sports betting assistant that predicts MLB game outcomes using machine learning. Get AI-generated picks for moneyline, point spread, and over/under bets — with confidence scores, odds, and historical win-rate breakdowns.

![Next.js](https://img.shields.io/badge/Next.js-15-black?style=flat-square&logo=next.js) ![Go](https://img.shields.io/badge/Go-1.21-00ADD8?style=flat-square&logo=go) ![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python) ![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?style=flat-square&logo=typescript)

---

## What It Does

BetGenie pulls together live MLB schedules, weather data, injury reports, and park factors, then runs them through trained RandomForest models to predict game outcomes. Results surface in a real-time dashboard where you can:

- Browse **AI Picks** — moneyline, spread, and over/under predictions with confidence percentages
- Review **Safe Picks** — high-confidence, heavy-favourite bets filtered by historical win rate
- Spot **Discrepancies** — arbitrage opportunities across sportsbooks
- Track **Your Bets** — save picks to a personal slip

Authentication is handled by Clerk; the backend stores user data in Supabase.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Frontend | Next.js 15, TypeScript, Tailwind CSS v4, Redux Toolkit, Zustand |
| Auth | Clerk |
| Backend | Go, `net/http`, `rs/cors` |
| Database | Supabase (PostgreSQL) |
| ML / AI | Python, scikit-learn (RandomForestClassifier), Flask |
| Data sources | MLB schedule scraper, weather API, injury logs, park factors |

---

## Project Structure

```
BetGenie/
├── front/               # Next.js 15 frontend
│   └── src/
│       ├── app/
│       │   ├── aipicks/     # AI picks page
│       │   ├── safepicks/   # Safe picks page
│       │   ├── yourbets/    # Saved bets page
│       │   └── sign-in/     # Clerk auth pages
│       ├── components/      # Shared UI components
│       └── store/           # Redux + Zustand state
├── backend/             # Go REST API
│   ├── cmd/api/main.go  # Entry point & routes
│   ├── internal/
│   │   ├── handlers/    # HTTP handlers (picks, bets, profile, webhooks)
│   │   ├── db/          # Supabase connection
│   │   └── models/      # Data models
│   └── middleware/      # CORS, logging, rate limiting
├── AI/                  # Python ML pipeline
│   ├── mlb_ai.py        # Main prediction logic
│   ├── mlb_ai_enhanced.py
│   ├── mlb_schedule_scraper.py
│   ├── injury.py        # Injury data ingestion
│   ├── parkfactors.py   # Park factor adjustments
│   ├── future_weather_scrape.py
│   └── *.pkl            # Trained model files
└── create_tables.sql    # Supabase schema
```

---

## ML Models

The AI pipeline trains on historical MLB game logs, weather, park factors, and injury data. Three separate models are trained:

| Model | Type | Target |
|---|---|---|
| Moneyline | RandomForestClassifier | Win / Loss |
| First-5 Spread | RandomForestClassifier | Cover / No Cover |
| Over/Under | RandomForestClassifier | Over / Under |

Features include rolling batting/pitching stats, park adjustment factors, temperature, wind, and active injury status for key players.

---

## Getting Started

### Prerequisites

- Node.js 18+, Yarn
- Go 1.21+
- Python 3.11+
- A [Supabase](https://supabase.com) project
- A [Clerk](https://clerk.com) application

### 1. Frontend

```bash
cd front
yarn install
cp .env.example .env.local   # add your Clerk publishable key
yarn dev
```

The app runs at `http://localhost:3000`.

### 2. Backend

```bash
cd backend
# create backend/internal/db/.env with your Supabase connection string:
# SUPABASE_DB_URL=postgresql://postgres:[PASSWORD]@db.[REF].supabase.co:5432/postgres

go run cmd/api/main.go
```

The API runs at `http://localhost:8080`. Run `node test_endpoints.js` to verify all routes.

### 3. Database

Apply the schema to your Supabase project:

```bash
# paste the contents of create_tables.sql into the Supabase SQL editor
```

### 4. AI Pipeline (optional, for retraining)

```bash
cd AI
pip install -r requirements.txt   # scikit-learn, pandas, flask, etc.
python mlb_ai.py                  # retrain and export .pkl models
python flask.py                   # serve predictions locally
```

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/aipicks` | AI-generated picks |
| GET | `/safepicks` | High-confidence safe picks |
| GET | `/discrepancies` | Arbitrage opportunities |
| GET | `/yourbets` | User's saved bets |
| GET | `/profile` | User profile |
| POST | `/webhooks/clerk` | Clerk user sync webhook |

---

## Contributors

- [@shubhmark](https://github.com/shubhmark) — ML pipeline, AI picks integration, frontend dashboard
- [@jswax](https://github.com/jswax) — backend API, frontend, scraping infrastructure
- [@markmaio](https://github.com/markmaio) — UI components, auth, notifications

---

## License

MIT
