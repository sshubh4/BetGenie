# BetGenie Backend Setup Guide

## 🚀 Quick Start

### 1. Run Backend (Without Database)
The backend will start without a database connection and return empty arrays:

```bash
cd BetGenie/backend
go run cmd/api/main.go
```

You should see:
```
⚠️  Using placeholder database URL - update internal/db/.env with real Supabase URL
✅ Backend will start without database connection
🚀 Go API listening on :8080
```

### 2. Test Endpoints
```bash
cd BetGenie
node test_endpoints.js
```

## 🗄️ Database Setup (Optional)

To connect to your Supabase database:

### 1. Create Environment File
Create `BetGenie/backend/internal/db/.env`:

```env
# Replace with your actual Supabase connection string
SUPABASE_DB_URL=postgresql://postgres:[YOUR_PASSWORD]@db.[YOUR_PROJECT_REF].supabase.co:5432/postgres
```

### 2. Get Your Supabase URL
1. Go to your Supabase project
2. Settings → Database
3. Copy the "Connection string" (Direct connection)
4. Replace `[YOUR_PASSWORD]` with your database password

### 3. Create Database Tables
Run this SQL in your Supabase SQL editor:

```sql
-- Copy the contents of create_tables.sql and run it
```

### 4. Restart Backend
```bash
go run cmd/api/main.go
```

You should now see:
```
✅ Connected to Supabase DB
🚀 Go API listening on :8080
```

## 🎯 API Endpoints

- `GET /health` - Health check
- `GET /aipicks` - AI generated picks
- `GET /safepicks` - Safe/high-confidence picks  
- `GET /discrepancies` - Arbitrage opportunities
- `GET /yourbets` - User bets (empty array)
- `GET /profile` - User profile (demo data)

## 🔧 Troubleshooting

### Backend won't start
- Make sure you're in the `BetGenie/backend` directory
- Run `go mod tidy` to install dependencies

### Database connection issues
- Verify your Supabase connection string is correct
- Check that your Supabase project is active
- The backend will still work without database connection

### Frontend shows "No picks available"
- This is normal if database tables are empty
- Use the scraping system or manually add data to populate tables

## 📝 Next Steps

1. **Start Frontend**: `cd BetGenie/front && npm run dev`
2. **Populate Data**: Use the AI scraping system or manually add picks
3. **Customize**: Modify handlers in `BetGenie/backend/handlers/` 