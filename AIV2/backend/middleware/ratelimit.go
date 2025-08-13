package middleware

import (
	"github.com/ulule/limiter/v3"
	memory "github.com/ulule/limiter/v3/drivers/store/memory"
	"github.com/ulule/limiter/v3/drivers/middleware/stdlib"
	"time"
)

var rate = limiter.Rate{
	Period: 1 * time.Minute,
	Limit: 60,
}

var store = memory.NewStore()

var RateLimit = stdlib.NewMiddleware(limiter.New(store, rate)).Handler

