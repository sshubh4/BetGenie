package supabase

type User struct {
	ID    string
	Name  string
	Email string
	Plan  string
}

type Bet struct {
	ID     string
	Pick   string
	Amount float64
	Status string
}

type Pick struct {
	ID         string
	Sport      string
	Matchup    string
	Pick       string
	Confidence int
	Odds       string
}

