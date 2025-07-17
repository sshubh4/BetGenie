package supabase

type Client struct {
	URL        string
	ServiceKey string
}

func NewClient(url, key string) *Client {
	return &Client{URL: url, ServiceKey: key}
}

