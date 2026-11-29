program reference_load_files_driver
  use sklearn_file_datasets,only:file_dataset,load_files
  use sklearn_feature_extraction,only:feature_string
  use sklearn_hashing_text,only:hashing_vectorizer
  use sklearn_common,only:dp,require
  implicit none
  type(file_dataset)::dataset,copy
  type(feature_string),allocatable::categories(:),extensions(:)
  type(hashing_vectorizer)::vectorizer
  character(:),allocatable::root,description,encoding,policy,original
  real(dp),allocatable::matrix(:,:)
  integer::content,shuffle,seed,has_encoding,has_description,ncat,next,integration,i,row
  call read_text(root)
  read(*,*)content,shuffle,seed,has_encoding,has_description,ncat,next,integration
  call read_text(policy)
  if(has_encoding==1)call read_text(encoding)
  if(has_description==1)call read_text(description)
  if(ncat>=0)then
    allocate(categories(ncat))
    do i=1,ncat
      call read_text(categories(i)%text)
    end do
  end if
  if(next>=0)then
    allocate(extensions(next))
    do i=1,next
      call read_text(extensions(i)%text)
    end do
  end if
  dataset=load_files(root,description,categories,content==1,shuffle==1,encoding,policy,seed,extensions)
  copy=load_files(root,description,categories,content==1,shuffle==1,encoding,policy,seed,extensions)
  call require(size(copy%filenames)==size(dataset%filenames),'load_files repeat size')
  call require(all(copy%target==dataset%target),'load_files repeat target order')
  if(size(dataset%filenames)>0)then
    original=dataset%filenames(1)%text;copy%filenames(1)%text='changed'//achar(0)//original
    call require(dataset%filenames(1)%text==original,'load_files filenames are independently owned')
    copy%target(1)=copy%target(1)+100
    call require(copy%target(1)/=dataset%target(1),'load_files targets are independently owned')
    if(allocated(dataset%data))then
      original=dataset%data(1)%text;copy%data(1)%text='changed'//achar(0)//original
      call require(dataset%data(1)%text==original,'load_files content is independently owned')
    end if
  end if
  print *,size(dataset%filenames),size(dataset%target_names),merge(1,0,allocated(dataset%data)), &
    merge(1,0,allocated(dataset%description))
  if(size(dataset%target)>0)print *,dataset%target
  do i=1,size(dataset%target_names)
    call emit_text(dataset%target_names(i)%text)
  end do
  do i=1,size(dataset%filenames)
    call emit_text(dataset%filenames(i)%text)
  end do
  if(allocated(dataset%description))call emit_text(dataset%description)
  if(allocated(dataset%data))then
    do i=1,size(dataset%data)
      call emit_text(dataset%data(i)%text)
    end do
  end if
  if(integration==1)then
    vectorizer%n_features=32;matrix=vectorizer%transform_dense(dataset%data)
    print *,size(matrix,1),size(matrix,2)
    do row=1,size(matrix,1)
      print '(*(ES26.17E3,1X))',matrix(row,:)
    end do
  end if
contains
  subroutine read_text(text)
    character(:),allocatable,intent(out)::text
    integer,allocatable::codes(:)
    integer::n,j
    read(*,*)n;allocate(codes(n));allocate(character(n)::text)
    if(n>0)read(*,*)codes
    do j=1,n
      text(j:j)=achar(codes(j))
    end do
  end subroutine
  subroutine emit_text(text)
    character(*),intent(in)::text
    integer::j
    print *,len(text)
    if(len(text)>0)print *,[(iachar(text(j:j)),j=1,len(text))]
  end subroutine
end program
