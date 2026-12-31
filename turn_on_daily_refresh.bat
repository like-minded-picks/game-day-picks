@echo off
rem Run this ONCE, on the computer that should do the work, to refresh every day at 10:00 AM
rem (that computer's clock). The computer must be on and signed in at that time.
rem To turn it off again:  schtasks /delete /tn "Sports Predictor"
schtasks /create /f /tn "Sports Predictor" /sc daily /st 10:00 /tr "\"%~dp0run_predictor.bat\" quiet"
pause
