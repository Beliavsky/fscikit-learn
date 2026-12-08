program test_kernel_names
 use sklearn_common,only:dp,require
 use sklearn_kernel_approximation,only:rbf_sampler,skewed_chi2_sampler,additive_chi2_sampler,nystroem,polynomial_count_sketch
 use sklearn_sparse,only:csr_from_dense,csr_matrix
 implicit none
 real(dp)::x(8,12)
 real(dp),allocatable::z(:,:)
 type(csr_matrix)::sparse
 character(80)::inputs(12)
 character(512)::arg
 character(32)::mode
 integer::u,c,cases,family,k,storage,i,groups=0
 call get_command_argument(1,arg);call get_command_argument(2,mode)
 if(len_trim(arg)==0)then
  call smoke();print *,'kernel names native passed';stop
 end if
 if(trim(arg)=='unfitted'.or.trim(arg)=='width')then
  call guard(trim(arg),trim(mode));error stop 'kernel naming guard accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)family,k,storage;read(u,*)x
  do i=1,12
   read(u,'(a)')inputs(i)
  end do
  sparse=csr_from_dense(x)
  select case(family)
  case(0)
   block
    type(rbf_sampler)::m,owned
    m%n_components=k
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(sparse)
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'names/transform width')
    m%n_components=1
    call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(1)
   block
    type(skewed_chi2_sampler)::m,owned
    m%n_components=k
    call m%fit(x)
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'names/transform width')
    m%n_components=1
    call compare(m%get_feature_names_out());owned=m
    call m%fit(x(:,:5))
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(2)
   block
    type(additive_chi2_sampler)::m,owned
    m%sample_steps=k;m%sample_interval=.4_dp
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(sparse)
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'names/transform width')
    m%sample_steps=2
    call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(3)
   block
    type(nystroem)::m,owned
    m%n_components=k
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(sparse)
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'names/transform width')
    m%n_components=1
    call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(4)
   block
    type(polynomial_count_sketch)::m,owned
    m%n_components=k
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(sparse)
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'names/transform width')
    m%n_components=1
    call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  end select
 end do
 close(u);print *,'kernel names Source passed',cases,groups
contains
 subroutine compare(actual)
  character(*),intent(in)::actual(:)
  character(160),allocatable::expected(:)
  integer::n,j
  read(u,*)n;allocate(expected(n))
  do j=1,n
   read(u,'(a)')expected(j)
  end do
  call require(size(actual)==n,'Source kernel name count')
  call require(all(actual==expected),'Source kernel feature name mismatch');groups=groups+1
 end subroutine
 subroutine smoke()
  type(additive_chi2_sampler)::m
  real(dp)::a(2,2)
  character(:),allocatable::names(:)
  a=1;call m%fit(a);names=m%get_feature_names_out(['a','b'])
  call require(size(names)==6.and.names(1)=='additivechi2sampler_a_sqrt','kernel naming smoke')
 end subroutine
 subroutine guard(action,family_arg)
  character(*),intent(in)::action,family_arg
  integer::f
  character(:),allocatable::names(:)
  real(dp)::a(2,2)
  read(family_arg,*)f;a=1
  select case(f)
  case(0)
   block
    type(rbf_sampler)::m
    if(action=='width')then
     call m%fit(a);names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(1)
   block
    type(skewed_chi2_sampler)::m
    if(action=='width')then
     call m%fit(a);names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(2)
   block
    type(additive_chi2_sampler)::m
    if(action=='width')then
     call m%fit(a);names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(3)
   block
    type(nystroem)::m
    if(action=='width')then
     call m%fit(a);names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(4)
   block
    type(polynomial_count_sketch)::m
    if(action=='width')then
     call m%fit(a);names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  end select
 end subroutine
end program
