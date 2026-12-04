// Wspolny testbench wariantow splotu. Funkcja top: -DTOP_FUNC=..., liczba obrazkow: argv[1].
// Zwraca 0 tylko przy pelnej zgodnosci z modelem bitowym.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "types.h"
#include "weights.h"

#ifndef TOP_FUNC
#define TOP_FUNC conv_v0
#endif
#ifndef NUM_TV
#define NUM_TV 10
#endif
#define STR2(x) #x
#define STR(x) STR2(x)

void TOP_FUNC(const in_t in[CIN][IMG_H][IMG_W], out_t out[COUT][IMG_H][IMG_W]);

static bool file_exists(const std::string &p) {
    FILE *f = fopen(p.c_str(), "r");
    if (f) fclose(f);
    return f != NULL;
}

static std::string find_tv_dir() {
#ifdef TV_DIR
    return std::string(STR(TV_DIR)) + "/";
#else
    // csim i cosim startuja w roznych podkatalogach work, wiec szukamy data/ w gore
    std::string up = "";
    for (int i = 0; i < 12; i++) {
        if (file_exists(up + "data/tv_in_00.txt")) return up + "data/";
        up += "../";
    }
    return "";
#endif
}

static bool read_vec(const std::string &path, int *buf, int n) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) { printf("BLAD: nie moge otworzyc %s\n", path.c_str()); return false; }
    for (int i = 0; i < n; i++) {
        if (fscanf(f, "%d", &buf[i]) != 1) {
            printf("BLAD: za malo liczb w %s (%d/%d)\n", path.c_str(), i, n);
            fclose(f);
            return false;
        }
    }
    fclose(f);
    return true;
}

static in_t  g_in[CIN][IMG_H][IMG_W];
static out_t g_out[COUT][IMG_H][IMG_W];
static int   g_buf_in[CIN * IMG_H * IMG_W];
static int   g_buf_exp[COUT * IMG_H * IMG_W];

int main(int argc, char **argv) {
    int ntv = NUM_TV;
    if (argc > 1) ntv = atoi(argv[1]);
    const std::string dir = find_tv_dir();
    if (dir.empty()) { printf("BLAD: nie znaleziono katalogu data/ z wektorami testowymi\n"); return 2; }
    printf("TB: top=%s, obrazkow=%d, katalog=%s\n", STR(TOP_FUNC), ntv, dir.c_str());

    long total_err = 0, total_px = 0;
    int shown = 0;
    for (int t = 0; t < ntv; t++) {
        char name[64];
        snprintf(name, sizeof(name), "tv_in_%02d.txt", t);
        if (!read_vec(dir + name, g_buf_in, CIN * IMG_H * IMG_W)) return 2;
        snprintf(name, sizeof(name), "tv_out_%02d.txt", t);
        if (!read_vec(dir + name, g_buf_exp, COUT * IMG_H * IMG_W)) return 2;

        for (int c = 0; c < CIN; c++)
            for (int h = 0; h < IMG_H; h++)
                for (int w = 0; w < IMG_W; w++)
                    g_in[c][h][w] = g_buf_in[(c * IMG_H + h) * IMG_W + w];

        TOP_FUNC(g_in, g_out);

        int err = 0;
        for (int c = 0; c < COUT; c++)
            for (int h = 0; h < IMG_H; h++)
                for (int w = 0; w < IMG_W; w++) {
                    const int got = (int)g_out[c][h][w];
                    const int exp = g_buf_exp[(c * IMG_H + h) * IMG_W + w];
                    total_px++;
                    if (got != exp) {
                        err++;
                        if (shown < 10) {
                            printf("  NIEZGODNOSC obraz %d [co=%d][oh=%d][ow=%d]: hw=%d oczekiwano=%d\n",
                                   t, c, h, w, got, exp);
                            shown++;
                        }
                    }
                }
        printf("  obraz %02d: bledow %d / %d\n", t, err, COUT * IMG_H * IMG_W);
        total_err += err;
    }
    printf("TB: lacznie bledow %ld / %ld pikseli\n", total_err, total_px);
    if (total_err == 0) {
        printf("TB: PASS - zgodne bit w bit z modelem bitowym\n");
        return 0;
    }
    printf("TB: FAIL\n");
    return 1;
}
