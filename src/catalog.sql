-- Catálogo v1. Los videos y resultados pesados se conservan fuera de DuckDB.
BEGIN TRANSACTION;

-- Obras, montajes y archivos fuente
CREATE TABLE works (
    work_id VARCHAR PRIMARY KEY,
    title   VARCHAR NOT NULL
);

CREATE TABLE editions (
    edition_id  VARCHAR PRIMARY KEY,
    work_id     VARCHAR NOT NULL REFERENCES works(work_id),
    label       VARCHAR NOT NULL,
    duration_us BIGINT CHECK (duration_us > 0)
);

CREATE TABLE assets (
    asset_id   VARCHAR PRIMARY KEY,
    edition_id VARCHAR NOT NULL REFERENCES editions(edition_id),
    kind       VARCHAR NOT NULL,
    uri        VARCHAR NOT NULL,
    sha256     VARCHAR NOT NULL,
    language   VARCHAR,
    offset_us  BIGINT NOT NULL DEFAULT 0,

    UNIQUE (asset_id, edition_id)
);

-- Procedencia de cada ejecución
CREATE TABLE runs (
    run_id        VARCHAR PRIMARY KEY,
    edition_id    VARCHAR NOT NULL REFERENCES editions(edition_id),
    experiment    VARCHAR NOT NULL,
    version       VARCHAR NOT NULL,
    code_revision VARCHAR NOT NULL,
    config_json   VARCHAR NOT NULL,
    created_utc   TIMESTAMP NOT NULL,

    UNIQUE (run_id, edition_id)
);

CREATE TABLE run_assets (
    run_id     VARCHAR NOT NULL,
    asset_id   VARCHAR NOT NULL,
    edition_id VARCHAR NOT NULL,

    PRIMARY KEY (run_id, asset_id),
    FOREIGN KEY (run_id, edition_id) REFERENCES runs(run_id, edition_id),
    FOREIGN KEY (asset_id, edition_id) REFERENCES assets(asset_id, edition_id)
);

-- Intervalos semiabiertos [inicio, fin) en el reloj de la edición
CREATE TABLE segments (
    segment_id VARCHAR PRIMARY KEY,
    run_id     VARCHAR NOT NULL REFERENCES runs(run_id),
    kind       VARCHAR NOT NULL,
    ordinal    BIGINT NOT NULL,
    start_us   BIGINT NOT NULL,
    end_us     BIGINT NOT NULL,

    CHECK (start_us >= 0 AND end_us > start_us),
    UNIQUE (run_id, kind, ordinal)
);

CREATE TABLE cue_text (
    segment_id VARCHAR PRIMARY KEY REFERENCES segments(segment_id),
    body       VARCHAR NOT NULL
);

-- Resultados y dependencias entre ejecuciones
CREATE TABLE artifacts (
    artifact_id    VARCHAR PRIMARY KEY,
    run_id         VARCHAR NOT NULL REFERENCES runs(run_id),
    kind           VARCHAR NOT NULL,
    uri            VARCHAR NOT NULL UNIQUE,
    sha256         VARCHAR NOT NULL,
    schema_version VARCHAR NOT NULL
);

CREATE TABLE run_inputs (
    run_id      VARCHAR NOT NULL REFERENCES runs(run_id),
    artifact_id VARCHAR NOT NULL REFERENCES artifacts(artifact_id),

    PRIMARY KEY (run_id, artifact_id)
);

-- Un subtítulo puede atravesar varios planos de la misma edición.
CREATE VIEW shot_cues AS
SELECT
    shot.segment_id AS shot_id,
    cue.segment_id AS cue_id,
    LEAST(shot.end_us, cue.end_us)
        - GREATEST(shot.start_us, cue.start_us) AS overlap_us
FROM segments AS shot
JOIN runs AS shot_run ON shot_run.run_id = shot.run_id
JOIN runs AS cue_run ON cue_run.edition_id = shot_run.edition_id
JOIN segments AS cue ON cue.run_id = cue_run.run_id
WHERE shot.kind = 'shot'
  AND cue.kind = 'cue'
  AND shot.start_us < cue.end_us
  AND cue.start_us < shot.end_us;

CREATE VIEW shot_subtitles AS
SELECT
    r.edition_id,
    shot.run_id AS shot_run,
    cue.run_id AS cue_run,
    shot.ordinal AS shot_number,
    cue.ordinal AS cue_number,
    t.body,
    x.shot_id,
    x.cue_id,
    x.overlap_us
FROM shot_cues AS x
JOIN segments AS shot ON shot.segment_id = x.shot_id
JOIN runs AS r ON r.run_id = shot.run_id
JOIN segments AS cue ON cue.segment_id = x.cue_id
JOIN cue_text AS t ON t.segment_id = cue.segment_id;

COMMIT;
