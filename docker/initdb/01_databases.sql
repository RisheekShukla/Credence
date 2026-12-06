-- Runs once, when the data volume is first created. The main database
-- (credence) is created by the image from POSTGRES_DB; this adds the test
-- database that `pytest -m db` uses. The vector extension itself is created
-- per database by migration 0001.
CREATE DATABASE credence_test OWNER credence;
