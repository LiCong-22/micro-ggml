CC      = gcc
CFLAGS  = -Wall -Wextra -std=c11 -O0 -g
LDFLAGS = -lm

TARGET  = test
OBJS    = test.o micro_ggml.o

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c micro_ggml.h
	$(CC) $(CFLAGS) -c -o $@ $<

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)
