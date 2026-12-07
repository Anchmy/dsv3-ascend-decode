#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#define CHECK_ACL(expr)                                                        \
    do {                                                                       \
        int check_acl_rc = static_cast<int>(expr);                              \
        if (check_acl_rc != 0) {                                                \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n",               \
                         check_acl_rc, __FILE__, __LINE__, #expr);               \
            std::exit(check_acl_rc);                                             \
        }                                                                      \
    } while (0)

inline bool ReadFile(const std::string &path, size_t fileSize,
                     void *buffer, size_t bufferSize)
{
    if (fileSize > bufferSize) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(static_cast<char *>(buffer), static_cast<std::streamsize>(fileSize));
    return in.good() || in.eof();
}

inline bool WriteFile(const std::string &path, const void *buffer, size_t size)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(static_cast<const char *>(buffer), static_cast<std::streamsize>(size));
    return out.good();
}
