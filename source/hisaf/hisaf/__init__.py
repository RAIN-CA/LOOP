# HiSAF / LOOP external Isaac Lab project.
#
# Task registration is NOT triggered by importing the bare package any more: every entry
# script does `import hisaf.tasks` explicitly (that is what registers the Gymnasium ids), and
# keeping this module light lets `hisaf.compat` / `hisaf.paths` be imported before the
# simulator starts without pulling the whole environment stack along.
