package main

import (
	"log"
	"net/http"
	"os"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"

	"betgenie-backend/config"
	"betgenie-backend/handlers"
	"betgenie-backend/middleware"
	"betgenie-backend/supabase"

