package db

import (
    "context"
    "fmt"
    "log"
    "os"
    "strings"
    "time"

    "github.com/jackc/pgx/v5"
    "github.com/jackc/pgx/v5/pgxpool"
    "github.com/joho/godotenv"
)

var Pool *pgxpool.Pool

func Init() {
    err := godotenv.Load("../../internal/db/.env")
    if err != nil {
        log.Printf("Warning: Could not load .env file: %v", err)
    }

    dbURL := os.Getenv("SUPABASE_DB_URL")
    if dbURL == "" {
        log.Println("Warning: SUPABASE_DB_URL not set - database functions will not work")
        log.Println("Create internal/db/.env with your Supabase connection string")
        return
    }

    // Skip connection if using placeholder URL
    if dbURL == "postgresql://postgres:your_password@db.your_project.supabase.co:5432/postgres" {
        log.Println("⚠️  Using placeholder database URL - update internal/db/.env with real Supabase URL")
        log.Println("✅ Backend will start without database connection")
        return
    }

    // Configure connection pool for smart cycling
    config, err := pgxpool.ParseConfig(dbURL)
    if err != nil {
        log.Printf("⚠️  Failed to parse database URL: %v", err)
        log.Println("✅ Backend will start without database connection")
        return
    }

    // Smart connection pool settings
    config.MaxConns = 10                    // Maximum connections in pool
    config.MinConns = 2                     // Minimum connections to maintain
    config.MaxConnLifetime = time.Hour      // Recycle connections every hour
    config.MaxConnIdleTime = time.Minute * 15 // Close idle connections after 15 mins
    config.HealthCheckPeriod = time.Minute * 5  // Health check every 5 minutes

    // Create connection pool with retry logic
    ctx, cancel := context.WithTimeout(context.Background(), time.Second*10)
    defer cancel()

    Pool, err = pgxpool.NewWithConfig(ctx, config)
    if err != nil {
        log.Printf("⚠️  Failed to create connection pool: %v", err)
        log.Println("✅ Backend will start without database connection")
        return
    }

    // Test the pool with a ping
    if err := Pool.Ping(ctx); err != nil {
        log.Printf("⚠️  Failed to ping database: %v", err)
        log.Println("✅ Backend will start without database connection")
        Pool.Close()
        Pool = nil
        return
    }

    fmt.Println("✅ Connected to Supabase DB with smart connection pooling")
    log.Printf("📊 Pool: Max=%d, Min=%d, Recycle=%v", 
        config.MaxConns, config.MinConns, config.MaxConnLifetime)
}

// GetConnection returns a connection from the pool with retry logic
func GetConnection(ctx context.Context) (*pgxpool.Conn, error) {
    if Pool == nil {
        return nil, fmt.Errorf("database pool not initialized")
    }

    // Retry logic for getting connection
    maxRetries := 3
    for i := 0; i < maxRetries; i++ {
        conn, err := Pool.Acquire(ctx)
        if err == nil {
            return conn, nil
        }

        log.Printf("Failed to acquire connection (attempt %d/%d): %v", i+1, maxRetries, err)
        
        if i < maxRetries-1 {
            time.Sleep(time.Millisecond * 100 * time.Duration(i+1)) // Exponential backoff
        }
    }

    return nil, fmt.Errorf("failed to acquire connection after %d retries", maxRetries)
}

// ExecuteWithRetry executes a query with automatic retry on connection failures
func ExecuteWithRetry(ctx context.Context, query string, args ...interface{}) error {
    if Pool == nil {
        return fmt.Errorf("database pool not initialized")
    }

    maxRetries := 3
    for i := 0; i < maxRetries; i++ {
        _, err := Pool.Exec(ctx, query, args...)
        if err == nil {
            return nil
        }

        // Check if it's a connection error that we should retry
        if isRetryableError(err) && i < maxRetries-1 {
            log.Printf("Retryable database error (attempt %d/%d): %v", i+1, maxRetries, err)
            time.Sleep(time.Millisecond * 200 * time.Duration(i+1))
            continue
        }

        return err
    }

    return fmt.Errorf("query failed after %d retries", maxRetries)
}

// QueryWithRetry executes a query with automatic retry on connection failures
func QueryWithRetry(ctx context.Context, query string, args ...interface{}) (pgx.Rows, error) {
    if Pool == nil {
        return nil, fmt.Errorf("database pool not initialized")
    }

    maxRetries := 3
    for i := 0; i < maxRetries; i++ {
        rows, err := Pool.Query(ctx, query, args...)
        if err == nil {
            return rows, nil
        }

        // Check if it's a connection error that we should retry
        if isRetryableError(err) && i < maxRetries-1 {
            log.Printf("Retryable database error (attempt %d/%d): %v", i+1, maxRetries, err)
            time.Sleep(time.Millisecond * 200 * time.Duration(i+1))
            continue
        }

        return nil, err
    }

    return nil, fmt.Errorf("query failed after %d retries", maxRetries)
}

// isRetryableError checks if an error is worth retrying
func isRetryableError(err error) bool {
    if err == nil {
        return false
    }
    
    errStr := strings.ToLower(err.Error())
    retryableErrors := []string{
        "broken pipe",
        "connection reset",
        "connection refused",
        "timeout",
        "connection lost",
        "server closed the connection",
        "no connection to the server",
        "connection reset by peer",
    }
    
    for _, retryable := range retryableErrors {
        if strings.Contains(errStr, retryable) {
            return true
        }
    }
    
    return false
}

// Close gracefully closes the connection pool
func Close() {
    if Pool != nil {
        Pool.Close()
        log.Println("📪 Database connection pool closed")
    }
}
