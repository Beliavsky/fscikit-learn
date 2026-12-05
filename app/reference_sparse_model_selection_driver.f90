program reference_sparse_model_selection_driver
 use sklearn_common,only:dp
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(select_from_model)::m
 type(linear_regression)::base
 type(csr_matrix)::rows,z
 type(csc_matrix)::x,back
 type(feature_string),allocatable::names(:),selected_names(:)
 logical,allocatable::mask(:)
 integer,allocatable::before(:),after(:),selected_indices(:)
 integer::u,v,storage,mode,cap,kind,p,n,ns,i
 real(dp)::threshold
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)storage,mode,cap,kind,threshold;read(u,*)p
 if(p>0)then;allocate(base%coef_(p));read(u,*)base%coef_;else;read(u,*);end if
 read(u,*)x%n_rows,x%n_cols,n,ns;allocate(x%indptr(ns),x%indices(n),x%data(n))
 read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 m%prefit=.true.;m%max_features=cap
 if(cap==-2)then
  m%max_features=-1
  if(storage==0)then;m%max_features_csr_func=>csr_cap
  else;m%max_features_csc_func=>csc_cap;end if
 end if
 if(kind==1)m%threshold='median'
 if(kind==2)then;m%threshold='value';m%numeric_threshold=threshold;end if
 allocate(names(x%n_cols));do i=1,size(names);names(i)%text='f'//achar(64+i);end do
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(mode==0)then
  allocate(m%estimator,source=base)
 else if(mode==1)then
  if(storage==0)then;call m%fit(rows,base,names)
  else;call m%fit(x,base,names);end if
 else
  if(storage==0)then;z=m%fit_transform(rows,base,names)
  else;z=m%fit_transform(x,base,names);end if
 end if
 if(allocated(base%coef_))base%coef_=0
 if(mode/=2)then
  if(storage==0)then;z=m%transform(rows)
  else;z=m%transform(x);end if
 end if
 mask=m%get_support();call emit('mask',real(merge(1,0,mask),dp))
 call emit('indices',real(m%get_support_indices(),dp));call emit('threshold',[m%threshold_value()])
 call emit('scores',m%feature_importances());call emit_csr('selected',z)
 if(count(mask)>0)then
  if(storage==0)then;back=m%inverse_transform(z)
  else
   ! Reuse the source-shaped CSC input to exercise direct CSC inverse as well.
   block
    use sklearn_csc,only:csc_from_csr
    type(csc_matrix)::columns
    columns=csc_from_csr(z);back=m%inverse_transform(columns)
   end block
  end if
  call emit_csc('inverse',back)
 else
  call emit('inverse_shape',[real(dp)::]);call emit('inverse_ptr',[real(dp)::])
  call emit('inverse_idx',[real(dp)::]);call emit('inverse_data',[real(dp)::])
 end if
 if(mode>0)then
  selected_names=m%get_feature_names_out(names);selected_indices=m%get_support_indices()
  call emit('names',real(pack([(i,i=1,size(mask))],mask),dp))
  do i=1,size(selected_names)
   if(selected_names(i)%text/=names(selected_indices(i))%text)error stop 'names mismatch'
  end do
 else;call emit('names',[real(dp)::]);end if
 call emit_csc('input',x);call random_seed(get=after)
 call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 integer function csr_cap(a)result(k)
  type(csr_matrix),intent(in)::a
  k=a%n_cols/2
 end function
 integer function csc_cap(a)result(k)
  type(csc_matrix),intent(in)::a
  k=a%n_cols/2
 end function
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
end program
