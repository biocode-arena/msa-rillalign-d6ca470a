#pragma once
#include "context.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Model matrices remain file-backed and are shared by all worker threads.
// Small vectors use normal stream reads. Large packed matrices can take a
// view without faulting or copying their pages during initialization.
class ModelBytes : public std::streambuf {
    void* start=MAP_FAILED;
    size_t length=0;
public:
    explicit ModelBytes(const string& file) {
        int fd=::open(file.c_str(),O_RDONLY);
        if (fd<0) throw std::runtime_error("cannot open encoder coefficients");
        struct stat info{};
        if (::fstat(fd,&info)==0 && info.st_size>0) {
            length=info.st_size;start=::mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
        }
        ::close(fd);
        if (start==MAP_FAILED) throw std::runtime_error("cannot map encoder coefficients");
        char *p=static_cast<char*>(start);setg(p,p,p+length);
    }
    ~ModelBytes() override {if (start!=MAP_FAILED) ::munmap(start,length);}
    const int8_t* take(size_t bytes) {
        if (bytes>size_t(egptr()-gptr())) throw std::runtime_error("truncated matrix data");
        auto p=gptr();setg(eback(),p+bytes,egptr());return reinterpret_cast<const int8_t*>(p);
    }
};
class ModelStream : public std::istream {
    ModelBytes buffer;
public:
    explicit ModelStream(const string& file):std::istream(nullptr),buffer(file) {rdbuf(&buffer);}
    const int8_t* take(size_t bytes) {return buffer.take(bytes);}
};
