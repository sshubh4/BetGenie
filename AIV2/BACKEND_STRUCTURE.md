# BetGenie Backend - Clean Structure

## 📁 Current Clean Structure

```
BetGenie/backend/
├── cmd/
│   └── api/
│       └── main.go              # Application entry point
├── internal/
│   ├── handlers/                # HTTP request handlers
│   │   ├── aipicks.go          # AI picks endpoints
│   │   ├── safepicks.go        # Safe picks endpoints  
│   │   ├── discrepancies.go    # Arbitrage opportunities
│   │   ├── yourbets.go         # User bets management
│   │   ├── profile.go          # User profile management
│   │   ├── clerk_webhook.go    # Clerk authentication webhook
│   │   ├── admin.go            # Admin endpoints
│   │   └── health.go           # Health check endpoint
│   ├── db/
│   │   ├── client.go           # Database connection
│   │   └── .env               # Database credentials
│   ├── models/                 # Data models
│   │   ├── user.go            # User model
│   │   ├── pick.go            # Pick model  
│   │   └── creditcard.go      # Payment model
│   └── config/
│       └── load.go            # Configuration loader
├── middleware/                 # HTTP middleware
│   ├── cors.go               # CORS handling
│   ├── logging.go            # Request logging
│   └── ratelimit.go          # Rate limiting
├── migrations/                # Database migrations
│   ├── 001_create_users_table.sql
│   └── 002_create_bets_table.sql
├── go.mod                     # Go dependencies
├── go.sum                     # Dependency checksums
└── README.md                  # Backend documentation
```

## 🎯 Structure Benefits

### ✅ Clean Separation of Concerns
- **`cmd/`** - Application entry points
- **`internal/`** - Private application code
- **`handlers/`** - HTTP request handling
- **`models/`** - Data structures
- **`middleware/`** - HTTP middleware
- **`migrations/`** - Database schema

### ✅ Standard Go Project Layout
- Follows Go community conventions
- Internal packages are not importable by external projects
- Clear separation between API layer and business logic

### ✅ Easy to Navigate
- Related files are grouped together
- Clear naming conventions
- Logical hierarchy

## 🚀 How to Use

### Run the API
```bash
cd BetGenie/backend
go run cmd/api/main.go
```

### Add New Handler
1. Create file in `internal/handlers/`
2. Add route in `cmd/api/main.go`
3. Test endpoint

### Add New Model
1. Create file in `internal/models/`
2. Import in handlers as needed

### Add Database Migration  
1. Create new `.sql` file in `migrations/`
2. Run against your database

This is a clean, professional Go backend structure! 🎉 