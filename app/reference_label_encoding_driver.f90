program reference_label_encoding_driver
  use sklearn_preprocessing,only:label_encoder,real_label_encoder,string_label_encoder
  use sklearn_feature_extraction,only:feature_string
  use sklearn_common,only:dp
  implicit none
  type(label_encoder)::ints
  type(real_label_encoder)::reals
  type(string_label_encoder)::strings
  integer::kind,n,m,i,j,k
  integer,allocatable::iy(:),iq(:),encoded(:),query(:),codes(:)
  real(dp),allocatable::ry(:),rq(:)
  type(feature_string),allocatable::sy(:),sq(:),back(:)
  read(*,*)kind,n,m
  select case(kind)
  case(0)
    allocate(iy(n),iq(m))
    if(n>0)read(*,*)iy
    if(m>0)read(*,*)iq
    encoded=ints%fit_transform(iy);query=ints%transform(iq)
    call emit_int('classes',ints%classes_)
    call emit_int('inverse',ints%inverse_transform(query))
    call ints%fit(iy)
    call emit_int('refit',ints%transform(iy))
  case(1)
    allocate(ry(n),rq(m))
    if(n>0)read(*,*)ry
    if(m>0)read(*,*)rq
    encoded=reals%fit_transform(ry);query=reals%transform(rq)
    print *,'classes',size(reals%classes_)
    print '(*(ES26.17E3,1X))',reals%classes_
    print *,'inverse',size(query)
    print '(*(ES26.17E3,1X))',reals%inverse_transform(query)
    call reals%fit(ry)
    call emit_int('refit',reals%transform(ry))
  case(2)
    allocate(sy(n),sq(m))
    do i=1,n+m
      read(*,*)k;allocate(codes(k))
      if(k>0)read(*,*)codes
      if(i<=n)then
        allocate(character(k)::sy(i)%text)
        do j=1,k
          sy(i)%text(j:j)=achar(codes(j))
        end do
      else
        allocate(character(k)::sq(i-n)%text)
        do j=1,k
          sq(i-n)%text(j:j)=achar(codes(j))
        end do
      end if
      deallocate(codes)
    end do
    encoded=strings%fit_transform(sy);query=strings%transform(sq)
    call emit_strings('classes',strings%classes_)
    back=strings%inverse_transform(query);call emit_strings('inverse',back)
    call strings%fit(sy)
    call emit_int('refit',strings%transform(sy))
  end select
  call emit_int('encoded',encoded);call emit_int('query',query)
contains
  subroutine emit_int(name,values)
    character(*),intent(in)::name
    integer,intent(in)::values(:)
    print *,name,size(values)
    print '(*(I0,1X))',values
  end subroutine
  subroutine emit_strings(name,values)
    character(*),intent(in)::name
    type(feature_string),intent(in)::values(:)
    integer::i,j
    print *,name,size(values)
    do i=1,size(values)
      print *,len(values(i)%text)
      print '(*(Z2.2))',(iachar(values(i)%text(j:j)),j=1,len(values(i)%text))
    end do
  end subroutine
end program
